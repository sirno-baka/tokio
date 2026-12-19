//! PopugOS process support.
//!
//! PopugOS delivers no SIGCHLD to parents and has no pidfd, so child exit
//! status is collected by a dedicated waiter thread per child: it blocks in
//! `waitpid` (kernel syscall 7) and publishes the result through a shared
//! cell that wakes the stored task waker. `try_wait` peeks at the same cell
//! without blocking. Child stdio pipes are registered with the mio poll
//! driver via `mio::popugos::SourceFd`.

use crate::io::{AsyncRead, AsyncWrite, PollEvented, ReadBuf};
use crate::process::kill::Kill;
use crate::process::SpawnedChild;

use mio::event::Source;
use mio::popugos::SourceFd;

use std::fmt;
use std::fs::File;
use std::future::Future;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, RawFd};
use std::os::popugos::syscall::{syscall2, syscall3};
use std::pin::Pin;
use std::process::{Child as StdChild, ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

// felix kernel syscall numbers (int 0x80, Linux/i386-style ABI).
const SYS_KILL: u32 = 37;
const SYS_FCNTL: u32 = 55;

// fcntl(2) command numbers and flag bits, as understood by the felix kernel.
const F_GETFL: u32 = 3;
const F_SETFL: u32 = 4;
const O_NONBLOCK: i32 = 0x800;

const SIGKILL: u32 = 9;
// felix reports raw negative error codes; ESRCH means "no such process".
const ESRCH: i32 = -3;

pub(crate) fn build_child(mut child: StdChild) -> io::Result<SpawnedChild> {
    let stdin = child.stdin.take().map(stdio).transpose()?;
    let stdout = child.stdout.take().map(stdio).transpose()?;
    let stderr = child.stderr.take().map(stdio).transpose()?;

    let pid = child.id();
    let shared = Arc::new(Shared {
        inner: Mutex::new(WaitInner {
            state: WaitState::Pending,
            waker: None,
        }),
    });

    // A waiter thread per child blocks in `waitpid` and publishes the exit
    // status. The thread is detached: it outlives the handle if the handle is
    // dropped early, which also guarantees the child is reaped (no zombies).
    let thread_shared = Arc::clone(&shared);
    std::thread::Builder::new().spawn(move || {
        let status = child.wait();
        let mut inner = thread_shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.state = WaitState::Done(status);
        let waker = inner.waker.take();
        drop(inner);
        if let Some(waker) = waker {
            waker.wake();
        }
    })?;

    Ok(SpawnedChild {
        child: Child { pid, shared },
        stdin,
        stdout,
        stderr,
    })
}

struct Shared {
    inner: Mutex<WaitInner>,
}

struct WaitInner {
    state: WaitState,
    waker: Option<Waker>,
}

enum WaitState {
    Pending,
    Done(io::Result<ExitStatus>),
}

pub(crate) struct Child {
    pid: u32,
    shared: Arc<Shared>,
}

impl Child {
    pub(crate) fn id(&self) -> u32 {
        self.pid
    }

    pub(crate) fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        match std::mem::replace(&mut inner.state, WaitState::Pending) {
            WaitState::Done(Ok(status)) => Ok(Some(status)),
            WaitState::Done(Err(err)) => Err(err),
            WaitState::Pending => Ok(None),
        }
    }
}

impl Kill for Child {
    fn kill(&mut self) -> io::Result<()> {
        // Avoid signaling a process that has already been reaped.
        if self.try_wait()?.is_some() {
            return Ok(());
        }
        let ret = unsafe { syscall2(SYS_KILL, self.pid, SIGKILL) };
        if ret < 0 && ret != ESRCH {
            return Err(err_from_code(ret));
        }
        Ok(())
    }
}

impl Future for Child {
    type Output = io::Result<ExitStatus>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut inner = self
            .get_mut()
            .shared
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        match &mut inner.state {
            WaitState::Pending => {
                inner.waker = Some(cx.waker().clone());
                Poll::Pending
            }
            WaitState::Done(_) => {
                match std::mem::replace(&mut inner.state, WaitState::Pending) {
                    WaitState::Done(status) => Poll::Ready(status),
                    WaitState::Pending => unreachable!(),
                }
            }
        }
    }
}

impl fmt::Debug for Child {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Child").field("pid", &self.pid).finish()
    }
}

#[derive(Debug)]
pub(crate) struct Pipe {
    // Actually a pipe is not a File. However, we are reusing `File` to get
    // close on drop. This is a similar trick as `mio`.
    fd: File,
}

impl<T: IntoRawFd> From<T> for Pipe {
    fn from(fd: T) -> Self {
        let fd = unsafe { File::from_raw_fd(fd.into_raw_fd()) };
        Self { fd }
    }
}

impl io::Read for &Pipe {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        (&self.fd).read(bytes)
    }
}

impl io::Write for &Pipe {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        (&self.fd).write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        (&self.fd).flush()
    }

    fn write_vectored(&mut self, bufs: &[io::IoSlice<'_>]) -> io::Result<usize> {
        (&self.fd).write_vectored(bufs)
    }
}

impl AsRawFd for Pipe {
    fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }
}

impl Source for Pipe {
    fn register(
        &mut self,
        registry: &mio::Registry,
        token: mio::Token,
        interest: mio::Interest,
    ) -> io::Result<()> {
        SourceFd(&self.as_raw_fd()).register(registry, token, interest)
    }

    fn reregister(
        &mut self,
        registry: &mio::Registry,
        token: mio::Token,
        interest: mio::Interest,
    ) -> io::Result<()> {
        SourceFd(&self.as_raw_fd()).reregister(registry, token, interest)
    }

    fn deregister(&mut self, registry: &mio::Registry) -> io::Result<()> {
        SourceFd(&self.as_raw_fd()).deregister(registry)
    }
}

pub(crate) struct ChildStdio {
    inner: PollEvented<Pipe>,
}

impl fmt::Debug for ChildStdio {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(fmt)
    }
}

impl AsRawFd for ChildStdio {
    fn as_raw_fd(&self) -> RawFd {
        self.inner.as_raw_fd()
    }
}

pub(super) fn stdio<T>(io: T) -> io::Result<ChildStdio>
where
    T: IntoRawFd,
{
    // Set the fd to nonblocking before we pass it to the event loop
    let pipe = Pipe::from(io);
    set_nonblocking(pipe.as_raw_fd(), true)?;

    PollEvented::new(pipe).map(|inner| ChildStdio { inner })
}

pub(super) fn convert_to_stdio(io: ChildStdio) -> io::Result<Stdio> {
    convert_to_blocking_file(io).map(Stdio::from)
}

fn convert_to_blocking_file(io: ChildStdio) -> io::Result<File> {
    let fd = io.inner.into_inner()?.fd;

    // Ensure that the fd to be inherited is set to *blocking* mode, as this
    // is the default that virtually all programs expect to have. Those
    // programs that know how to work with nonblocking stdio will know how to
    // change it to blocking mode.
    set_nonblocking(fd.as_raw_fd(), false)?;

    Ok(fd)
}

fn set_nonblocking(fd: RawFd, nonblocking: bool) -> io::Result<()> {
    unsafe {
        let previous = syscall3(SYS_FCNTL, fd as u32, F_GETFL, 0);
        if previous < 0 {
            return Err(err_from_code(previous));
        }
        let next = if nonblocking {
            previous | O_NONBLOCK
        } else {
            previous & !O_NONBLOCK
        };
        let ret = syscall3(SYS_FCNTL, fd as u32, F_SETFL, next as u32);
        if ret < 0 {
            return Err(err_from_code(ret));
        }
    }

    Ok(())
}

impl AsyncWrite for ChildStdio {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.inner.poll_write(cx, buf)
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        self.inner.poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        true
    }
}

impl AsyncRead for ChildStdio {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        // Safety: pipes support reading into uninitialized memory
        unsafe { self.inner.poll_read(cx, buf) }
    }
}

fn err_from_code(code: i32) -> io::Error {
    // felix syscalls return negative error codes; io::Error expects the
    // positive errno form (same convention as the mio popugos backend).
    io::Error::from_raw_os_error(-code)
}