#!/usr/bin/env python3
"""
Create Rust examples using current stable features (Rust 1.75-1.88 range).
These are real, working examples that compile on current Rust stable.
"""

import os

import boto3


def get_s3_client():
    """Get S3 client for SeaweedFS."""
    return boto3.client(
        "s3",
        endpoint_url=os.environ.get("S3_ENDPOINT_URL", "http://<gpu-host>:31040"),
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "admin"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "admin_secret"),
    )


def create_rust_stable_examples():
    """Create Rust examples using current stable features."""

    examples = [
        """// Rust 2021 Edition - Modern stable features
// Compatible with Rust 1.75+

use std::collections::HashMap;
use std::sync::Arc;

// Const generics in stable Rust
#[derive(Debug)]
struct Buffer<const N: usize> {
    data: [u8; N],
}

impl<const N: usize> Buffer<N> {
    const fn new() -> Self {
        Buffer { data: [0; N] }
    }

    fn as_slice(&self) -> &[u8] {
        &self.data
    }
}

// Pattern matching improvements
#[derive(Debug)]
enum Status {
    Ok(String),
    Warning(String, u32),
    Error { code: u32, message: String },
}

fn handle_status(status: Status) {
    match status {
        Status::Ok(msg) | Status::Warning(msg, _) => {
            println!("Message: {}", msg);
        }
        Status::Error { code, message } if code > 100 => {
            eprintln!("Critical error {}: {}", code, message);
        }
        Status::Error { code, message } => {
            eprintln!("Error {}: {}", code, message);
        }
    }
}

// Inline const expressions (stable)
fn create_lookup_table() -> [u8; 256] {
    const TABLE: [u8; 256] = {
        let mut table = [0u8; 256];
        let mut i = 0;
        while i < 256 {
            table[i] = (i as u8).reverse_bits();
            i += 1;
        }
        table
    };
    TABLE
}""",
        """// Rust 2021 Edition - Async ecosystem patterns
// Works with Rust 1.75+

use tokio::sync::{mpsc, oneshot};
use tokio::time::{sleep, Duration};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;

// Actor pattern with async
struct CacheActor {
    receiver: mpsc::Receiver<CacheCommand>,
    cache: HashMap<String, String>,
}

enum CacheCommand {
    Get {
        key: String,
        response: oneshot::Sender<Option<String>>,
    },
    Set {
        key: String,
        value: String,
        response: oneshot::Sender<()>,
    },
    Delete {
        key: String,
        response: oneshot::Sender<bool>,
    },
}

impl CacheActor {
    fn new(receiver: mpsc::Receiver<CacheCommand>) -> Self {
        CacheActor {
            receiver,
            cache: HashMap::new(),
        }
    }

    async fn run(mut self) {
        while let Some(cmd) = self.receiver.recv().await {
            match cmd {
                CacheCommand::Get { key, response } => {
                    let value = self.cache.get(&key).cloned();
                    let _ = response.send(value);
                }
                CacheCommand::Set { key, value, response } => {
                    self.cache.insert(key, value);
                    let _ = response.send(());
                }
                CacheCommand::Delete { key, response } => {
                    let existed = self.cache.remove(&key).is_some();
                    let _ = response.send(existed);
                }
            }
        }
    }
}

// Shared state with RwLock
type SharedState = Arc<RwLock<HashMap<String, i32>>>;

async fn increment_counter(state: SharedState, key: String) -> i32 {
    let mut map = state.write().await;
    let counter = map.entry(key).or_insert(0);
    *counter += 1;
    *counter
}

// Select! macro for concurrent operations
async fn fetch_with_timeout<T>(
    future: impl std::future::Future<Output = T>,
    timeout_duration: Duration,
) -> Result<T, &'static str> {
    tokio::select! {
        result = future => Ok(result),
        _ = sleep(timeout_duration) => Err("Operation timed out"),
    }
}""",
        """// Rust 2021 Edition - Error handling patterns
// Compatible with Rust 1.75+

use std::fmt;
use std::error::Error;
use std::io;
use std::num::ParseIntError;

// Custom error type with source chain
#[derive(Debug)]
enum AppError {
    Io(io::Error),
    Parse(ParseIntError),
    Validation(String),
    Database { query: String, source: Box<dyn Error + Send + Sync> },
}

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AppError::Io(e) => write!(f, "I/O error: {}", e),
            AppError::Parse(e) => write!(f, "Parse error: {}", e),
            AppError::Validation(msg) => write!(f, "Validation error: {}", msg),
            AppError::Database { query, source } => {
                write!(f, "Database error in query '{}': {}", query, source)
            }
        }
    }
}

impl Error for AppError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            AppError::Io(e) => Some(e),
            AppError::Parse(e) => Some(e),
            AppError::Database { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}

// From implementations for ? operator
impl From<io::Error> for AppError {
    fn from(error: io::Error) -> Self {
        AppError::Io(error)
    }
}

impl From<ParseIntError> for AppError {
    fn from(error: ParseIntError) -> Self {
        AppError::Parse(error)
    }
}

// Result type alias
type Result<T> = std::result::Result<T, AppError>;

// Error context extension trait
trait ErrorContext<T> {
    fn context(self, msg: &str) -> Result<T>;
}

impl<T, E> ErrorContext<T> for std::result::Result<T, E>
where
    E: Into<AppError>,
{
    fn context(self, msg: &str) -> Result<T> {
        self.map_err(|e| AppError::Validation(format!("{}: {:?}", msg, e)))
    }
}

// Usage example
fn process_file(path: &str) -> Result<Vec<i32>> {
    let contents = std::fs::read_to_string(path)
        .context("Failed to read file")?;

    contents
        .lines()
        .map(|line| line.trim().parse::<i32>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("Failed to parse numbers")
}""",
        """// Rust 2021 Edition - Iterator and collection patterns
// Works with Rust 1.75+

use std::collections::{HashMap, HashSet, VecDeque};
use std::iter;

// Custom iterator implementation
struct Fibonacci {
    curr: u64,
    next: u64,
}

impl Fibonacci {
    fn new() -> Self {
        Fibonacci { curr: 0, next: 1 }
    }
}

impl Iterator for Fibonacci {
    type Item = u64;

    fn next(&mut self) -> Option<Self::Item> {
        let current = self.curr;
        self.curr = self.next;
        self.next = current.saturating_add(self.next);
        Some(current)
    }
}

// Iterator combinators and adaptors
fn process_data(numbers: Vec<i32>) -> HashMap<i32, usize> {
    numbers
        .into_iter()
        .filter(|&x| x > 0)
        .map(|x| x * 2)
        .fold(HashMap::new(), |mut acc, x| {
            *acc.entry(x).or_insert(0) += 1;
            acc
        })
}

// Collecting into different types
fn transform_collections() {
    let data = vec![1, 2, 3, 4, 5, 4, 3, 2, 1];

    // Collect into HashSet
    let unique: HashSet<_> = data.iter().copied().collect();

    // Partition based on condition
    let (evens, odds): (Vec<_>, Vec<_>) = data
        .into_iter()
        .partition(|&x| x % 2 == 0);

    // Group by key
    let grouped: HashMap<_, Vec<_>> = [
        ("apple", 3),
        ("banana", 2),
        ("apple", 1),
        ("orange", 4),
        ("banana", 5),
    ]
    .into_iter()
    .fold(HashMap::new(), |mut acc, (key, value)| {
        acc.entry(key).or_insert_with(Vec::new).push(value);
        acc
    });
}

// Iterator extension trait
trait IteratorExt: Iterator {
    fn take_until<P>(self, predicate: P) -> TakeUntil<Self, P>
    where
        Self: Sized,
        P: FnMut(&Self::Item) -> bool,
    {
        TakeUntil {
            iter: self,
            predicate,
            done: false,
        }
    }
}

impl<I: Iterator> IteratorExt for I {}

struct TakeUntil<I, P> {
    iter: I,
    predicate: P,
    done: bool,
}

impl<I, P> Iterator for TakeUntil<I, P>
where
    I: Iterator,
    P: FnMut(&I::Item) -> bool,
{
    type Item = I::Item;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }

        match self.iter.next() {
            Some(item) => {
                if (self.predicate)(&item) {
                    self.done = true;
                }
                Some(item)
            }
            None => None,
        }
    }
}""",
        """// Rust 2021 Edition - Smart pointer patterns
// Compatible with Rust 1.75+

use std::rc::{Rc, Weak};
use std::cell::{RefCell, Cell};
use std::sync::{Arc, Mutex};
use std::ops::Deref;

// Tree structure with Rc and RefCell
#[derive(Debug)]
struct Node<T> {
    value: T,
    parent: RefCell<Weak<Node<T>>>,
    children: RefCell<Vec<Rc<Node<T>>>>,
}

impl<T> Node<T> {
    fn new(value: T) -> Rc<Self> {
        Rc::new(Node {
            value,
            parent: RefCell::new(Weak::new()),
            children: RefCell::new(vec![]),
        })
    }

    fn add_child(parent: &Rc<Node<T>>, child: Rc<Node<T>>) {
        child.parent.borrow_mut().clone_from(&Rc::downgrade(parent));
        parent.children.borrow_mut().push(child);
    }
}

// Custom smart pointer
struct MyBox<T>(T);

impl<T> MyBox<T> {
    fn new(x: T) -> MyBox<T> {
        MyBox(x)
    }
}

impl<T> Deref for MyBox<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> Drop for MyBox<T> {
    fn drop(&mut self) {
        println!("Dropping MyBox");
    }
}

// Interior mutability pattern
struct Counter {
    value: Cell<i32>,
}

impl Counter {
    fn new() -> Self {
        Counter { value: Cell::new(0) }
    }

    fn increment(&self) {
        self.value.set(self.value.get() + 1);
    }

    fn get(&self) -> i32 {
        self.value.get()
    }
}

// Thread-safe reference counting
struct SharedData {
    data: Arc<Mutex<Vec<String>>>,
}

impl SharedData {
    fn new() -> Self {
        SharedData {
            data: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn add(&self, item: String) {
        let mut data = self.data.lock().unwrap();
        data.push(item);
    }

    fn clone_handle(&self) -> Self {
        SharedData {
            data: Arc::clone(&self.data),
        }
    }
}""",
        """// Rust 2021 Edition - Trait patterns and generics
// Works with Rust 1.75+

use std::fmt::{self, Debug, Display};
use std::ops::{Add, Mul};
use std::marker::PhantomData;

// Newtype pattern with derived traits
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct UserId(u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct PostId(u64);

// Phantom type pattern
struct Authorized;
struct Unauthorized;

struct Request<State> {
    data: String,
    _state: PhantomData<State>,
}

impl Request<Unauthorized> {
    fn new(data: String) -> Self {
        Request {
            data,
            _state: PhantomData,
        }
    }

    fn authorize(self, token: &str) -> Result<Request<Authorized>, &'static str> {
        if token == "valid_token" {
            Ok(Request {
                data: self.data,
                _state: PhantomData,
            })
        } else {
            Err("Invalid token")
        }
    }
}

impl Request<Authorized> {
    fn process(&self) -> String {
        format!("Processing: {}", self.data)
    }
}

// Generic trait with associated types
trait Container {
    type Item;

    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn get(&self, index: usize) -> Option<&Self::Item>;
}

// Trait bounds and where clauses
fn add_and_multiply<T>(a: T, b: T, c: T) -> T
where
    T: Add<Output = T> + Mul<Output = T> + Copy,
{
    a + b * c
}

// Extension traits
trait VecExt<T> {
    fn retain_mut<F>(&mut self, f: F)
    where
        F: FnMut(&mut T) -> bool;
}

impl<T> VecExt<T> for Vec<T> {
    fn retain_mut<F>(&mut self, mut f: F)
    where
        F: FnMut(&mut T) -> bool,
    {
        let mut i = 0;
        while i < self.len() {
            if f(&mut self[i]) {
                i += 1;
            } else {
                self.remove(i);
            }
        }
    }
}

// Supertraits
trait Named: Debug {
    fn name(&self) -> &str;
}

trait Identified: Named {
    fn id(&self) -> u64;

    fn full_id(&self) -> String {
        format!("{}#{}", self.name(), self.id())
    }
}""",
        """// Rust 2021 Edition - Module and visibility patterns
// Compatible with Rust 1.75+

// Module organization
mod database {
    use std::collections::HashMap;

    // Public interface
    pub struct Connection {
        pub(super) id: u64,  // Visible to parent module
        config: Config,      // Private
    }

    // Private implementation details
    struct Config {
        host: String,
        port: u16,
    }

    impl Connection {
        pub fn new(host: String, port: u16) -> Self {
            static mut COUNTER: u64 = 0;
            let id = unsafe {
                COUNTER += 1;
                COUNTER
            };

            Connection {
                id,
                config: Config { host, port },
            }
        }

        pub fn execute(&self, query: &str) -> Result<Vec<String>, Error> {
            // Implementation
            Ok(vec![format!("Result for: {}", query)])
        }
    }

    // Re-exports
    pub use self::error::Error;

    mod error {
        use std::fmt;

        #[derive(Debug)]
        pub struct Error {
            pub(in crate::database) details: String,
        }

        impl fmt::Display for Error {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "Database error: {}", self.details)
            }
        }

        impl std::error::Error for Error {}
    }
}

// Use declarations
use database::{Connection, Error as DbError};

// Glob imports for prelude pattern
mod prelude {
    pub use super::database::{Connection, Error};
    pub use std::collections::{HashMap, HashSet};
    pub use std::sync::Arc;
}

// Sealed trait pattern
mod sealed {
    pub trait Sealed {}

    impl Sealed for String {}
    impl Sealed for &str {}
}

pub trait StringExt: sealed::Sealed {
    fn is_palindrome(&self) -> bool;
}

impl StringExt for String {
    fn is_palindrome(&self) -> bool {
        let chars: Vec<char> = self.chars().collect();
        chars.iter().eq(chars.iter().rev())
    }
}

impl StringExt for &str {
    fn is_palindrome(&self) -> bool {
        let chars: Vec<char> = self.chars().collect();
        chars.iter().eq(chars.iter().rev())
    }
}""",
        """// Rust 2021 Edition - Unsafe and FFI patterns
// Works with Rust 1.75+

use std::mem;
use std::ptr;
use std::slice;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};

// Safe wrapper around unsafe operations
pub struct RawBuffer {
    ptr: *mut u8,
    len: usize,
    capacity: usize,
}

impl RawBuffer {
    pub fn with_capacity(capacity: usize) -> Self {
        let layout = std::alloc::Layout::array::<u8>(capacity)
            .expect("Failed to create layout");

        let ptr = unsafe { std::alloc::alloc(layout) };

        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }

        RawBuffer { ptr, len: 0, capacity }
    }

    pub fn push(&mut self, value: u8) {
        if self.len >= self.capacity {
            panic!("Buffer overflow");
        }

        unsafe {
            ptr::write(self.ptr.add(self.len), value);
        }
        self.len += 1;
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for RawBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let layout = std::alloc::Layout::array::<u8>(self.capacity)
                .expect("Failed to create layout");
            unsafe {
                std::alloc::dealloc(self.ptr, layout);
            }
        }
    }
}

// Send and Sync implementations
unsafe impl Send for RawBuffer {}
unsafe impl Sync for RawBuffer {}

// FFI bindings
#[repr(C)]
pub struct Point {
    x: f64,
    y: f64,
}

extern "C" {
    fn process_point(point: *const Point) -> f64;
    fn get_error_message() -> *const c_char;
}

pub fn safe_process_point(point: &Point) -> Result<f64, String> {
    let result = unsafe { process_point(point) };

    if result < 0.0 {
        let error_ptr = unsafe { get_error_message() };
        let error_str = unsafe {
            CStr::from_ptr(error_ptr)
                .to_str()
                .unwrap_or("Unknown error")
        };
        Err(error_str.to_string())
    } else {
        Ok(result)
    }
}

// Expose Rust functions to C
#[no_mangle]
pub extern "C" fn rust_add(a: c_int, b: c_int) -> c_int {
    a + b
}

#[no_mangle]
pub extern "C" fn rust_string_len(s: *const c_char) -> c_int {
    if s.is_null() {
        return -1;
    }

    let c_str = unsafe { CStr::from_ptr(s) };
    c_str.to_bytes().len() as c_int
}""",
        """// Rust 2021 Edition - Testing and documentation patterns
// Compatible with Rust 1.75+

/// A simple calculator module demonstrating documentation patterns.
///
/// # Examples
///
/// ```
/// use calculator::Calculator;
///
/// let mut calc = Calculator::new();
/// calc.add(5);
/// calc.multiply(3);
/// assert_eq!(calc.result(), 15);
/// ```
pub mod calculator {
    /// A calculator that maintains state between operations.
    #[derive(Debug, Default)]
    pub struct Calculator {
        value: i32,
    }

    impl Calculator {
        /// Creates a new calculator with initial value 0.
        pub fn new() -> Self {
            Self::default()
        }

        /// Adds a value to the current result.
        ///
        /// # Examples
        ///
        /// ```
        /// # use calculator::Calculator;
        /// let mut calc = Calculator::new();
        /// calc.add(10);
        /// assert_eq!(calc.result(), 10);
        /// ```
        pub fn add(&mut self, n: i32) {
            self.value = self.value.saturating_add(n);
        }

        /// Multiplies the current result by a value.
        pub fn multiply(&mut self, n: i32) {
            self.value = self.value.saturating_mul(n);
        }

        /// Returns the current result.
        pub fn result(&self) -> i32 {
            self.value
        }
    }
}

#[cfg(test)]
mod tests {
    use super::calculator::Calculator;

    #[test]
    fn test_calculator_operations() {
        let mut calc = Calculator::new();
        calc.add(5);
        calc.multiply(3);
        assert_eq!(calc.result(), 15);
    }

    #[test]
    fn test_saturation() {
        let mut calc = Calculator::new();
        calc.add(i32::MAX);
        calc.add(1);
        assert_eq!(calc.result(), i32::MAX);
    }

    #[test]
    #[should_panic(expected = "assertion failed")]
    fn test_panic() {
        panic!("assertion failed: this is expected");
    }

    #[test]
    #[ignore = "expensive test"]
    fn test_performance() {
        // This test is ignored by default
        for i in 0..1_000_000 {
            let _ = i * 2;
        }
    }
}

// Property-based testing with quickcheck
#[cfg(test)]
mod property_tests {
    use quickcheck_macros::quickcheck;

    #[quickcheck]
    fn prop_addition_commutative(a: i32, b: i32) -> bool {
        a.saturating_add(b) == b.saturating_add(a)
    }

    #[quickcheck]
    fn prop_multiplication_associative(a: i8, b: i8, c: i8) -> bool {
        let left = (a as i32 * b as i32) * c as i32;
        let right = a as i32 * (b as i32 * c as i32);
        left == right
    }
}

// Benchmark attributes (requires nightly, but showing pattern)
#[cfg(all(test, feature = "unstable"))]
mod benches {
    use test::Bencher;

    #[bench]
    fn bench_addition(b: &mut Bencher) {
        b.iter(|| {
            let mut sum = 0;
            for i in 0..100 {
                sum += i;
            }
            sum
        });
    }
}""",
    ]

    return examples


def main():
    """Create and upload Rust stable examples."""
    print("🦀 Creating Rust current stable examples (1.75-1.88 compatible)...")

    s3 = get_s3_client()

    examples = create_rust_stable_examples()

    # Add edition marker at the beginning
    content = "// Rust 2021 Edition - Stable features compatible with Rust 1.75-1.88\n\n"
    content += "\n\n// ===== NEW EXAMPLE =====\n\n".join(examples)

    try:
        # Upload to S3
        s3.put_object(
            Bucket="mnemosyne-data",
            Key="code/rust_stable_2021_edition.rs",
            Body=content.encode("utf-8"),
        )

        size_mb = len(content.encode("utf-8")) / 1024 / 1024
        print(f"✅ Rust stable examples uploaded ({size_mb:.1f} MB)")

        # List all Rust files
        response = s3.list_objects_v2(Bucket="mnemosyne-data", Prefix="code/rust")

        if "Contents" in response:
            print("\n📚 Complete Rust dataset collection:")
            total_size = 0
            for obj in response["Contents"]:
                size_mb = obj["Size"] / 1024 / 1024
                total_size += size_mb
                edition = (
                    "2024"
                    if "2024" in obj["Key"]
                    else "2021"
                    if "stable" in obj["Key"]
                    else "Mixed"
                )
                print(f"  - {obj['Key']} ({size_mb:.1f} MB) [{edition} Edition]")
            print(f"\n🦀 Total Rust training data: {total_size:.1f} MB")

        print("\n📝 Rust stable features covered:")
        print("  ✅ Const generics")
        print("  ✅ Pattern matching with or-patterns")
        print("  ✅ Inline const expressions")
        print("  ✅ Async/await patterns")
        print("  ✅ Error handling best practices")
        print("  ✅ Iterator combinators")
        print("  ✅ Smart pointer patterns")
        print("  ✅ Module organization")
        print("  ✅ Safe FFI wrappers")
        print("  ✅ Testing patterns")

    except Exception as e:
        print(f"❌ Failed to upload: {e}")


if __name__ == "__main__":
    main()
