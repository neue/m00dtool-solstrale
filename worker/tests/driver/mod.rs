//! m00d's side of the worker protocol, as little of it as a test needs: segments of shared
//! memory, and a worker process that is written lines and read lines of.

#![allow(dead_code)] // Not every test uses all of it.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

/// Longer than anything a test waits for takes, but on a machine that is hard at work.
pub const SOON: Duration = Duration::from_secs(60);

pub struct Worker {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Receiver<Value>,
    /// The worker's half of the handshake.
    pub hello: Value,
}

impl Worker {
    pub fn start(mut command: Command, features: &[&str]) -> Self {
        let command = command.stdin(Stdio::piped()).stdout(Stdio::piped());
        let mut child = command.spawn().expect("the worker starts");
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let (send, lines) = channel();
        std::thread::spawn(move || {
            for line in stdout.lines().map_while(Result::ok) {
                // A test program that stands in for a worker says a few words of its own.
                let from = line.find('{').unwrap_or(line.len());
                if let Ok(message) = serde_json::from_str(&line[from..])
                    && send.send(message).is_err()
                {
                    return;
                }
            }
        });
        let mut worker = Self { stdin: child.stdin.take(), child, lines, hello: Value::Null };
        worker.send(&json!({
            "m00d": 1, "protocol": 1, "pack": "test", "nodes": [], "features": features,
        }));
        worker.hello = worker.next();
        assert_eq!(worker.hello["protocol"], 1, "{}", worker.hello);
        worker
    }

    pub fn send(&mut self, message: &Value) {
        let stdin = self.stdin.as_mut().expect("stdin is open");
        writeln!(stdin, "{message}").and_then(|()| stdin.flush()).expect("the worker reads");
    }

    /// The next line, which has to come soon.
    pub fn next(&self) -> Value {
        self.lines.recv_timeout(SOON).expect("the worker answers")
    }

    /// The next line, if one comes within `time`.
    pub fn within(&self, time: Duration) -> Option<Value> {
        match self.lines.recv_timeout(time) {
            Ok(line) => Some(line),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => panic!("the worker has gone"),
        }
    }

    /// The reply to the request `id`, with what progress came before it left out. Pictures on
    /// the way are taken.
    pub fn reply(&mut self, id: u64) -> Value {
        loop {
            let line = self.next();
            assert_eq!(line["id"], id, "{line}");
            if line.get("ok").is_some() {
                return line;
            }
            if line["partial"] == true {
                self.send(&json!({ "taken": id }));
            }
        }
    }

    /// Closes stdin, as m00d does to stop a worker, and waits for it to end.
    pub fn close(mut self) -> (ExitStatus, Duration) {
        let began = Instant::now();
        drop(self.stdin.take());
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return (status, began.elapsed());
            }
            assert!(began.elapsed() < SOON, "the worker does not end");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

mod sys {
    use std::ffi::{c_char, c_int, c_void};

    unsafe extern "C" {
        pub fn shm_open(name: *const c_char, oflag: c_int, ...) -> c_int;
        pub fn shm_unlink(name: *const c_char) -> c_int;
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }
}

/// A segment of shared memory, gone with its name when dropped.
pub struct Segment {
    pub name: String,
    ptr: *mut u8,
    len: usize,
}

impl Segment {
    pub fn new(len: usize) -> Self {
        use std::os::fd::{AsRawFd, FromRawFd};
        use std::sync::atomic::{AtomicU32, Ordering};
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        let name = format!("/m00dt-{:x}-{number:x}", std::process::id());
        let c_name = std::ffi::CString::new(name.clone()).unwrap();
        // O_RDWR | O_CREAT | O_EXCL.
        let flags =
            if cfg!(target_os = "macos") { 0x2 | 0x200 | 0x800 } else { 0o2 | 0o100 | 0o200 };
        // SAFETY: a valid C string, and the mode that O_CREAT wants.
        let fd = unsafe { sys::shm_open(c_name.as_ptr(), flags, 0o600) };
        assert!(fd >= 0, "{name}: {}", std::io::Error::last_os_error());
        // SAFETY: a new descriptor that nothing else owns.
        let file = unsafe { std::fs::File::from_raw_fd(fd) };
        file.set_len(len as u64).unwrap();
        // SAFETY: all of the object just made: readable, writable and shared.
        let ptr = unsafe { sys::mmap(std::ptr::null_mut(), len, 3, 1, file.as_raw_fd(), 0) };
        assert!(ptr as isize != -1, "{}", std::io::Error::last_os_error());
        Self { name, ptr: ptr.cast(), len }
    }

    pub fn holding(bytes: &[u8]) -> Self {
        let segment = Self::new(bytes.len());
        // SAFETY: as many bytes as were just mapped, which nothing else uses yet.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), segment.ptr, bytes.len()) };
        segment
    }

    /// What it holds now.
    pub fn floats(&self) -> Vec<f32> {
        // SAFETY: a page-aligned mapping, copied out at once. The worker may write it only
        // when the test is not reading.
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<f32>(), self.len / 4) }.to_vec()
    }
}

impl Drop for Segment {
    fn drop(&mut self) {
        let c_name = std::ffi::CString::new(self.name.clone()).unwrap();
        // SAFETY: the range mmap returned, unmapped once, and a valid C string.
        unsafe {
            sys::munmap(self.ptr.cast(), self.len);
            sys::shm_unlink(c_name.as_ptr());
        }
    }
}

/// Tables of a geometry segment, put one after another.
#[derive(Default)]
pub struct Tables {
    pub bytes: Vec<u8>,
    /// Where each is, as a request says it.
    pub layout: serde_json::Map<String, Value>,
}

impl Tables {
    pub fn floats<const N: usize>(&mut self, name: &str, entries: &[[f32; N]]) {
        self.put(name, entries.len(), entries.as_flattened().iter().map(|v| v.to_le_bytes()));
    }

    pub fn indices<const N: usize>(&mut self, name: &str, entries: &[[u32; N]]) {
        self.put(name, entries.len(), entries.as_flattened().iter().map(|v| v.to_le_bytes()));
    }

    fn put(&mut self, name: &str, count: usize, values: impl Iterator<Item = [u8; 4]>) {
        let place = json!({ "offset": self.bytes.len(), "count": count });
        self.layout.insert(name.to_owned(), place);
        self.bytes.extend(values.flatten());
    }
}
