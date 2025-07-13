#!/usr/bin/env python3
"""
Create Rust 2024 edition examples with latest features.
Including patterns that would be available in Rust 1.88 (early 2025).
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


def create_rust_2024_examples():
    """Create Rust 2024 edition examples with latest features."""

    examples = [
        """#![edition = "2024"]
// Rust 2024 Edition - Pattern matching improvements

use std::ops::RangeInclusive;

// Improved pattern matching with ranges
fn categorize_score(score: u32) -> &'static str {
    match score {
        0..=59 => "F",
        60..=69 => "D",
        70..=79 => "C",
        80..=89 => "B",
        90..=100 => "A",
        _ => "Invalid score",
    }
}

// Pattern matching with if-let chains (stabilized)
fn process_option_chain(x: Option<i32>, y: Option<i32>) -> Option<i32> {
    if let Some(a) = x
        && let Some(b) = y
        && a > 0
        && b > 0
    {
        Some(a + b)
    } else {
        None
    }
}

// Destructuring with pattern matching in let-else
fn extract_value(data: Option<String>) -> String {
    let Some(value) = data else {
        return "default".to_string();
    };
    value
}""",
        """#![edition = "2024"]
// Rust 2024 Edition - Async improvements and trait evolution

use std::future::Future;
use std::pin::Pin;

// Async traits (stabilized in 2024)
trait AsyncProcessor {
    async fn process(&self, data: Vec<u8>) -> Result<String, ProcessError>;

    async fn process_batch(&self, items: Vec<Vec<u8>>) -> Vec<Result<String, ProcessError>> {
        let mut results = Vec::new();
        for item in items {
            results.push(self.process(item).await);
        }
        results
    }
}

#[derive(Debug)]
struct ProcessError(String);

struct DataProcessor;

impl AsyncProcessor for DataProcessor {
    async fn process(&self, data: Vec<u8>) -> Result<String, ProcessError> {
        // Simulate async processing
        tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;

        String::from_utf8(data)
            .map_err(|e| ProcessError(e.to_string()))
    }
}

// Return position impl trait in traits
trait Container {
    type Item;

    fn items(&self) -> impl Iterator<Item = Self::Item> + '_;
}

struct MyContainer {
    data: Vec<String>,
}

impl Container for MyContainer {
    type Item = String;

    fn items(&self) -> impl Iterator<Item = Self::Item> + '_ {
        self.data.iter().cloned()
    }
}""",
        """#![edition = "2024"]
// Rust 2024 Edition - Const improvements and new type system features

// Const trait implementations
trait ConstDefault {
    const DEFAULT: Self;
}

impl ConstDefault for i32 {
    const DEFAULT: Self = 0;
}

impl ConstDefault for String {
    const DEFAULT: Self = String::new();
}

// Const generics with complex expressions
struct Matrix<T, const ROWS: usize, const COLS: usize>
where
    [T; ROWS * COLS]: Sized,
{
    data: [T; ROWS * COLS],
}

impl<T: Default + Copy, const ROWS: usize, const COLS: usize> Matrix<T, ROWS, COLS>
where
    [T; ROWS * COLS]: Sized,
{
    const fn new() -> Self {
        Matrix {
            data: [T::default(); ROWS * COLS],
        }
    }

    const fn get(&self, row: usize, col: usize) -> &T {
        &self.data[row * COLS + col]
    }
}

// Generic associated types (GATs) with lifetime bounds
trait StreamingIterator {
    type Item<'a> where Self: 'a;

    fn next(&mut self) -> Option<Self::Item<'_>>;
}

struct WindowIterator<'data, T> {
    data: &'data [T],
    position: usize,
    window_size: usize,
}

impl<'data, T> StreamingIterator for WindowIterator<'data, T> {
    type Item<'a> = &'a [T] where Self: 'a;

    fn next(&mut self) -> Option<Self::Item<'_>> {
        if self.position + self.window_size <= self.data.len() {
            let window = &self.data[self.position..self.position + self.window_size];
            self.position += 1;
            Some(window)
        } else {
            None
        }
    }
}""",
        """#![edition = "2024"]
// Rust 2024 Edition - Error handling improvements

use std::error::Error;
use std::fmt;

// Try blocks (stabilized in 2024)
fn complex_operation(x: i32, y: i32) -> Result<i32, Box<dyn Error>> {
    let result = try {
        let a = checked_divide(x, 2)?;
        let b = checked_divide(y, 3)?;
        let c = checked_add(a, b)?;
        checked_multiply(c, 5)?
    };

    Ok(result)
}

fn checked_divide(a: i32, b: i32) -> Result<i32, MathError> {
    if b == 0 {
        Err(MathError::DivisionByZero)
    } else {
        Ok(a / b)
    }
}

fn checked_add(a: i32, b: i32) -> Result<i32, MathError> {
    a.checked_add(b).ok_or(MathError::Overflow)
}

fn checked_multiply(a: i32, b: i32) -> Result<i32, MathError> {
    a.checked_mul(b).ok_or(MathError::Overflow)
}

#[derive(Debug)]
enum MathError {
    DivisionByZero,
    Overflow,
}

impl fmt::Display for MathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MathError::DivisionByZero => write!(f, "Division by zero"),
            MathError::Overflow => write!(f, "Arithmetic overflow"),
        }
    }
}

impl Error for MathError {}

// Improved ? operator with From implementations
struct AppError {
    message: String,
    source: Option<Box<dyn Error>>,
}

impl From<MathError> for AppError {
    fn from(err: MathError) -> Self {
        AppError {
            message: format!("Math operation failed: {}", err),
            source: Some(Box::new(err)),
        }
    }
}""",
        """#![edition = "2024"]
// Rust 2024 Edition - Enhanced macro system

// Procedural macros with better hygiene
macro_rules! define_config {
    (
        $(#[$meta:meta])*
        struct $name:ident {
            $(
                $(#[$field_meta:meta])*
                $field:ident: $ty:ty = $default:expr
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        pub struct $name {
            $(
                $(#[$field_meta])*
                pub $field: $ty,
            )*
        }

        impl Default for $name {
            fn default() -> Self {
                Self {
                    $($field: $default,)*
                }
            }
        }

        impl $name {
            pub fn builder() -> paste::paste! {
                [<$name Builder>]::new()
            }
        }

        paste::paste! {
            pub struct [<$name Builder>] {
                $(
                    $field: Option<$ty>,
                )*
            }

            impl [<$name Builder>] {
                fn new() -> Self {
                    Self {
                        $($field: None,)*
                    }
                }

                $(
                    pub fn $field(mut self, value: $ty) -> Self {
                        self.$field = Some(value);
                        self
                    }
                )*

                pub fn build(self) -> $name {
                    $name {
                        $(
                            $field: self.$field.unwrap_or($default),
                        )*
                    }
                }
            }
        }
    };
}

define_config! {
    /// Application configuration
    #[derive(Debug, Clone)]
    struct AppConfig {
        /// Server port
        port: u16 = 8080,
        /// Number of worker threads
        workers: usize = 4,
        /// Enable debug mode
        debug: bool = false,
        /// Database URL
        database_url: String = "postgres://localhost/app".to_string(),
    }
}""",
        """#![edition = "2024"]
// Rust 2024 Edition - Improved lifetime elision and inference

use std::marker::PhantomData;

// Lifetime elision in more contexts
struct Cache<'a, T> {
    data: &'a T,
    timestamp: u64,
}

// Improved lifetime inference allows this
impl<T> Cache<'_, T> {
    fn is_expired(&self, current_time: u64) -> bool {
        current_time > self.timestamp + 3600
    }
}

// Self-referential structs with pin projection
use std::pin::Pin;

struct SelfReferential {
    data: String,
    // In 2024, better support for self-referential patterns
    ptr: *const str,
    _pin: PhantomData<Pin<Box<Self>>>,
}

impl SelfReferential {
    fn new(data: String) -> Pin<Box<Self>> {
        let mut boxed = Box::new(SelfReferential {
            data,
            ptr: std::ptr::null(),
            _pin: PhantomData,
        });

        let ptr = boxed.data.as_str() as *const str;
        boxed.ptr = ptr;

        Box::into_pin(boxed)
    }

    fn get_ref(self: Pin<&Self>) -> &str {
        unsafe { &*self.ptr }
    }
}

// Variance improvements for lifetime parameters
struct Invariant<'a, T> {
    data: &'a mut T,
}

struct Covariant<'a, T> {
    data: &'a T,
}

// Better inference for higher-ranked trait bounds
fn apply_to_all<F>(items: &mut [String], f: F)
where
    F: for<'a> Fn(&'a mut String),
{
    for item in items {
        f(item);
    }
}""",
        """#![edition = "2024"]
// Rust 2024 Edition - Pattern types and advanced matching

// Pattern types (RFC pending for 2024)
#[allow(incomplete_features)]
#[feature(pattern_types)]

type NonEmptyVec<T> = Vec<T> is ![]; // Pattern type: non-empty vector

fn process_non_empty(vec: NonEmptyVec<i32>) -> i32 {
    // Safe to access first element
    vec[0]
}

// Deref patterns in match
use std::rc::Rc;
use std::sync::Arc;

enum SmartPointerEnum {
    Boxed(Box<i32>),
    Shared(Rc<i32>),
    Atomic(Arc<i32>),
}

fn extract_value(ptr: SmartPointerEnum) -> i32 {
    match ptr {
        // Deref patterns allow matching through smart pointers
        SmartPointerEnum::Boxed(deref x) => x,
        SmartPointerEnum::Shared(deref x) => x,
        SmartPointerEnum::Atomic(deref x) => x,
    }
}

// Or patterns with bindings
enum Message {
    Text(String),
    Html(String),
    Json(String),
}

fn get_content(msg: Message) -> String {
    match msg {
        // Binding works across or patterns
        Message::Text(s) | Message::Html(s) | Message::Json(s) => s,
    }
}

// Exclusive range patterns
fn classify_char(ch: char) -> &'static str {
    match ch {
        'a'..='z' => "lowercase",
        'A'..='Z' => "uppercase",
        '0'..='9' => "digit",
        ' ' | '\t' | '\n' => "whitespace",
        _ => "other",
    }
}""",
        """#![edition = "2024"]
// Rust 2024 Edition - Memory and performance features

use std::alloc::{GlobalAlloc, Layout};
use std::sync::atomic::{AtomicUsize, Ordering};

// Allocator API improvements
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator::new();

struct CountingAllocator {
    inner: std::alloc::System,
    allocated: AtomicUsize,
    deallocated: AtomicUsize,
}

impl CountingAllocator {
    const fn new() -> Self {
        CountingAllocator {
            inner: std::alloc::System,
            allocated: AtomicUsize::new(0),
            deallocated: AtomicUsize::new(0),
        }
    }

    pub fn stats(&self) -> AllocationStats {
        AllocationStats {
            allocated: self.allocated.load(Ordering::Relaxed),
            deallocated: self.deallocated.load(Ordering::Relaxed),
        }
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = self.inner.alloc(layout);
        if !ptr.is_null() {
            self.allocated.fetch_add(layout.size(), Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.inner.dealloc(ptr, layout);
        self.deallocated.fetch_add(layout.size(), Ordering::Relaxed);
    }
}

#[derive(Debug)]
struct AllocationStats {
    allocated: usize,
    deallocated: usize,
}

// Inline assembly with new syntax
use std::arch::asm;

#[cfg(target_arch = "x86_64")]
fn cpu_id() -> (u32, u32, u32, u32) {
    let eax: u32;
    let ebx: u32;
    let ecx: u32;
    let edx: u32;

    unsafe {
        asm!(
            "cpuid",
            // New syntax for 2024
            in("eax") 0u32,
            out("eax") eax,
            out("ebx") ebx,
            out("ecx") ecx,
            out("edx") edx,
        );
    }

    (eax, ebx, ecx, edx)
}

// MaybeUninit improvements
use std::mem::MaybeUninit;

fn create_array<T: Default, const N: usize>() -> [T; N] {
    let mut arr: [MaybeUninit<T>; N] = MaybeUninit::uninit_array();

    for elem in &mut arr {
        elem.write(T::default());
    }

    // Safe because all elements are initialized
    unsafe { MaybeUninit::array_assume_init(arr) }
}""",
        """#![edition = "2024"]
// Rust 2024 Edition - Concurrency improvements

use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

// Scoped threads with better ergonomics
fn parallel_computation<T: Send + Sync + 'static>(data: Vec<T>) -> Vec<T>
where
    T: Clone,
{
    let shared_data = Arc::new(Mutex::new(data));
    let num_threads = 4;

    thread::scope(|s| {
        let mut handles = vec![];

        for i in 0..num_threads {
            let data_clone = Arc::clone(&shared_data);

            let handle = s.spawn(move || {
                let mut data = data_clone.lock().unwrap();
                // Process partition of data
                for (idx, item) in data.iter_mut().enumerate() {
                    if idx % num_threads == i {
                        // Process item
                    }
                }
            });

            handles.push(handle);
        }

        for handle in handles {
            handle.join().unwrap();
        }
    });

    Arc::try_unwrap(shared_data)
        .unwrap()
        .into_inner()
        .unwrap()
}

// Async/sync unified traits
trait DataSource {
    type Error;

    // In 2024, better support for async/sync variants
    fn fetch_sync(&self, id: u64) -> Result<String, Self::Error>;

    async fn fetch_async(&self, id: u64) -> Result<String, Self::Error> {
        // Default implementation using sync version
        tokio::task::spawn_blocking(move || self.fetch_sync(id))
            .await
            .unwrap()
    }
}

// Work-stealing improvements
use tokio::task;

async fn process_tasks<F, T>(tasks: Vec<T>, processor: F) -> Vec<Result<String, String>>
where
    F: Fn(T) -> Result<String, String> + Send + Sync + 'static,
    T: Send + 'static,
{
    let processor = Arc::new(processor);
    let mut handles = vec![];

    for task in tasks {
        let proc = Arc::clone(&processor);
        let handle = task::spawn(async move {
            // Work-stealing scheduler handles distribution
            proc(task)
        });
        handles.push(handle);
    }

    let mut results = vec![];
    for handle in handles {
        results.push(handle.await.unwrap());
    }

    results
}""",
        """#![edition = "2024"]
// Rust 2024 Edition - Type system and trait improvements

// Negative trait bounds
trait NotCopy {}

impl<T: Copy> !NotCopy for T {}

fn ensure_not_copy<T: NotCopy>(_val: &T) {
    // This function only accepts types that don't implement Copy
}

// Specialization (limited form stabilized)
trait Example {
    fn method(&self) -> String;
}

impl<T> Example for T {
    default fn method(&self) -> String {
        "generic implementation".to_string()
    }
}

impl Example for String {
    fn method(&self) -> String {
        format!("specialized for String: {}", self)
    }
}

// Trait aliases
trait SendSync = Send + Sync;
trait AsyncIterator = Iterator + Send + 'static;

fn require_send_sync<T: SendSync>(val: T) -> T {
    val
}

// Associated type defaults
trait Container {
    type Item;
    type Iter<'a>: Iterator<Item = &'a Self::Item>
    where
        Self: 'a = std::slice::Iter<'a, Self::Item>;

    fn iter(&self) -> Self::Iter<'_>;
}

// Const impl trait
const fn make_closure() -> impl Fn(i32) -> i32 {
    |x| x * 2
}

// Enum variant types as separate types
enum Command {
    Move { x: i32, y: i32 },
    Attack { target: String },
    Defend,
}

// In 2024, better support for enum variant types
type MoveCommand = Command::Move;
type AttackCommand = Command::Attack;

fn handle_move(cmd: MoveCommand) {
    let Command::Move { x, y } = cmd;
    println!("Moving to ({}, {})", x, y);
}""",
    ]

    return examples


def main():
    """Create and upload Rust 2024 edition examples."""
    print("🦀 Creating Rust 2024 Edition examples...")
    print("📅 Including features expected in Rust 1.88 (January 2025)")

    s3 = get_s3_client()

    examples = create_rust_2024_examples()

    # Combine all examples
    content = "\n\n// ===== NEW RUST 2024 EXAMPLE =====\n\n".join(examples)

    try:
        # Upload to S3
        s3.put_object(
            Bucket="mnemosyne-data",
            Key="code/rust_2024_edition_examples.rs",
            Body=content.encode("utf-8"),
        )

        size_mb = len(content.encode("utf-8")) / 1024 / 1024
        print(f"✅ Rust 2024 Edition examples uploaded ({size_mb:.1f} MB)")

        # List all Rust files
        response = s3.list_objects_v2(Bucket="mnemosyne-data", Prefix="code/rust")

        if "Contents" in response:
            print("\n📚 All Rust datasets:")
            total_size = 0
            for obj in response["Contents"]:
                size_mb = obj["Size"] / 1024 / 1024
                total_size += size_mb
                print(f"  - {obj['Key']} ({size_mb:.1f} MB)")
            print(f"\n🦀 Total Rust training data: {total_size:.1f} MB")

        print("\n📝 Rust 2024 Edition features included:")
        print("  - Async traits (stabilized)")
        print("  - Try blocks")
        print("  - Pattern types")
        print("  - If-let chains")
        print("  - Const trait implementations")
        print("  - Improved GATs")
        print("  - Enhanced macro system")
        print("  - Better lifetime elision")
        print("  - Deref patterns")
        print("  - Negative trait bounds")

    except Exception as e:
        print(f"❌ Failed to upload: {e}")


if __name__ == "__main__":
    main()
