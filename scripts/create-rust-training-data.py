#!/usr/bin/env python3
"""
Create comprehensive Rust training data with real-world patterns.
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


def create_rust_web_examples():
    """Create Rust web development examples."""

    web_examples = [
        """// Actix-web REST API example
use actix_web::{web, App, HttpResponse, HttpServer, Result};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct User {
    id: u32,
    name: String,
    email: String,
}

async fn get_users() -> Result<HttpResponse> {
    let users = vec![
        User { id: 1, name: "Alice".to_string(), email: "alice@example.com".to_string() },
        User { id: 2, name: "Bob".to_string(), email: "bob@example.com".to_string() },
    ];
    Ok(HttpResponse::Ok().json(users))
}

async fn create_user(user: web::Json<User>) -> Result<HttpResponse> {
    println!("Creating user: {} with email: {}", user.name, user.email);
    Ok(HttpResponse::Created().json(&user.into_inner()))
}

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    HttpServer::new(|| {
        App::new()
            .route("/users", web::get().to(get_users))
            .route("/users", web::post().to(create_user))
    })
    .bind("127.0.0.1:8080")?
    .run()
    .await
}""",
        """// Tokio async runtime example
use tokio::net::{TcpListener, TcpStream};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use std::error::Error;

async fn handle_connection(mut socket: TcpStream) -> Result<(), Box<dyn Error>> {
    let mut buffer = [0; 1024];

    loop {
        let n = socket.read(&mut buffer).await?;

        if n == 0 {
            return Ok(());
        }

        socket.write_all(&buffer[0..n]).await?;
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let listener = TcpListener::bind("127.0.0.1:8080").await?;
    println!("Server listening on port 8080");

    loop {
        let (socket, addr) = listener.accept().await?;
        println!("New connection from: {}", addr);

        tokio::spawn(async move {
            if let Err(e) = handle_connection(socket).await {
                eprintln!("Error handling connection: {}", e);
            }
        });
    }
}""",
        """// Database operations with SQLx
use sqlx::{postgres::PgPoolOptions, Pool, Postgres};
use chrono::{DateTime, Utc};

#[derive(Debug, sqlx::FromRow)]
struct Post {
    id: i32,
    title: String,
    content: String,
    author: String,
    created_at: DateTime<Utc>,
}

struct BlogRepository {
    pool: Pool<Postgres>,
}

impl BlogRepository {
    async fn new(database_url: &str) -> Result<Self, sqlx::Error> {
        let pool = PgPoolOptions::new()
            .max_connections(5)
            .connect(database_url)
            .await?;

        Ok(BlogRepository { pool })
    }

    async fn create_post(&self, title: &str, content: &str, author: &str) -> Result<Post, sqlx::Error> {
        let post = sqlx::query_as!(
            Post,
            r#"
            INSERT INTO posts (title, content, author, created_at)
            VALUES ($1, $2, $3, $4)
            RETURNING id, title, content, author, created_at
            "#,
            title,
            content,
            author,
            Utc::now()
        )
        .fetch_one(&self.pool)
        .await?;

        Ok(post)
    }

    async fn get_posts(&self, limit: i64) -> Result<Vec<Post>, sqlx::Error> {
        let posts = sqlx::query_as!(
            Post,
            r#"
            SELECT id, title, content, author, created_at
            FROM posts
            ORDER BY created_at DESC
            LIMIT $1
            "#,
            limit
        )
        .fetch_all(&self.pool)
        .await?;

        Ok(posts)
    }
}""",
        """// gRPC service implementation
use tonic::{transport::Server, Request, Response, Status};

pub mod hello_world {
    tonic::include_proto!("helloworld");
}

use hello_world::{
    greeter_server::{Greeter, GreeterServer},
    HelloReply, HelloRequest,
};

#[derive(Default)]
pub struct MyGreeter {}

#[tonic::async_trait]
impl Greeter for MyGreeter {
    async fn say_hello(
        &self,
        request: Request<HelloRequest>,
    ) -> Result<Response<HelloReply>, Status> {
        let name = request.into_inner().name;

        let reply = HelloReply {
            message: format!("Hello, {}! Welcome to Rust gRPC.", name),
        };

        Ok(Response::new(reply))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let addr = "[::1]:50051".parse()?;
    let greeter = MyGreeter::default();

    println!("GreeterServer listening on {}", addr);

    Server::builder()
        .add_service(GreeterServer::new(greeter))
        .serve(addr)
        .await?;

    Ok(())
}""",
    ]

    return "\n\n// ===== NEW WEB EXAMPLE =====\n\n".join(web_examples)


def create_rust_systems_examples():
    """Create Rust systems programming examples."""

    systems_examples = [
        """// Custom allocator implementation
use std::alloc::{GlobalAlloc, Layout};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

struct TrackingAllocator;

static ALLOCATED: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ret = std::alloc::System.alloc(layout);
        if !ret.is_null() {
            ALLOCATED.fetch_add(layout.size(), Ordering::SeqCst);
        }
        ret
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        std::alloc::System.dealloc(ptr, layout);
        ALLOCATED.fetch_sub(layout.size(), Ordering::SeqCst);
    }
}

#[global_allocator]
static GLOBAL: TrackingAllocator = TrackingAllocator;

pub fn print_memory_usage() {
    let bytes = ALLOCATED.load(Ordering::SeqCst);
    println!("Current memory usage: {} bytes", bytes);
}""",
        """// Lock-free data structure - SPSC queue
use std::sync::atomic::{AtomicUsize, Ordering};
use std::cell::UnsafeCell;

pub struct SPSCQueue<T> {
    buffer: Box<[UnsafeCell<Option<T>>]>,
    capacity: usize,
    head: AtomicUsize,
    tail: AtomicUsize,
}

unsafe impl<T: Send> Send for SPSCQueue<T> {}
unsafe impl<T: Send> Sync for SPSCQueue<T> {}

impl<T> SPSCQueue<T> {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity.is_power_of_two());

        let mut buffer = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            buffer.push(UnsafeCell::new(None));
        }

        SPSCQueue {
            buffer: buffer.into_boxed_slice(),
            capacity,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    pub fn push(&self, value: T) -> Result<(), T> {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);

        let next_head = (head + 1) & (self.capacity - 1);

        if next_head == tail {
            return Err(value);
        }

        unsafe {
            (*self.buffer[head].get()) = Some(value);
        }

        self.head.store(next_head, Ordering::Release);
        Ok(())
    }

    pub fn pop(&self) -> Option<T> {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Relaxed);

        if head == tail {
            return None;
        }

        let value = unsafe {
            (*self.buffer[tail].get()).take()
        };

        self.tail.store((tail + 1) & (self.capacity - 1), Ordering::Release);
        value
    }
}""",
        """// FFI with C libraries
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};

#[link(name = "crypto")]
extern "C" {
    fn SHA256(data: *const u8, len: usize, hash: *mut u8) -> *mut u8;
}

pub fn sha256(data: &[u8]) -> Vec<u8> {
    let mut hash = vec![0u8; 32];
    unsafe {
        SHA256(data.as_ptr(), data.len(), hash.as_mut_ptr());
    }
    hash
}

#[no_mangle]
pub extern "C" fn rust_function(input: *const c_char) -> *mut c_char {
    let c_str = unsafe {
        assert!(!input.is_null());
        CStr::from_ptr(input)
    };

    let rust_str = c_str.to_str().unwrap();
    let result = format!("Processed: {}", rust_str);

    CString::new(result).unwrap().into_raw()
}

#[no_mangle]
pub extern "C" fn rust_free_string(s: *mut c_char) {
    unsafe {
        if s.is_null() {
            return;
        }
        CString::from_raw(s);
    }
}""",
        """// Custom derive macro implementation
use proc_macro::TokenStream;
use quote::quote;
use syn::{parse_macro_input, DeriveInput};

#[proc_macro_derive(Builder)]
pub fn derive_builder(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let name = &input.ident;
    let builder_name = syn::Ident::new(&format!("{}Builder", name), name.span());

    let fields = match &input.data {
        syn::Data::Struct(data) => &data.fields,
        _ => panic!("Builder can only be derived for structs"),
    };

    let field_names: Vec<_> = fields.iter()
        .filter_map(|f| f.ident.as_ref())
        .collect();

    let field_types: Vec<_> = fields.iter()
        .map(|f| &f.ty)
        .collect();

    let builder_fields = field_names.iter().zip(field_types.iter())
        .map(|(name, ty)| {
            quote! {
                #name: Option<#ty>
            }
        });

    let builder_methods = field_names.iter().zip(field_types.iter())
        .map(|(name, ty)| {
            quote! {
                pub fn #name(mut self, value: #ty) -> Self {
                    self.#name = Some(value);
                    self
                }
            }
        });

    let build_fields = field_names.iter()
        .map(|name| {
            quote! {
                #name: self.#name.ok_or(concat!(stringify!(#name), " is not set"))?
            }
        });

    let expanded = quote! {
        pub struct #builder_name {
            #(#builder_fields,)*
        }

        impl #builder_name {
            pub fn new() -> Self {
                Self {
                    #(#field_names: None,)*
                }
            }

            #(#builder_methods)*

            pub fn build(self) -> Result<#name, &'static str> {
                Ok(#name {
                    #(#build_fields,)*
                })
            }
        }

        impl #name {
            pub fn builder() -> #builder_name {
                #builder_name::new()
            }
        }
    };

    TokenStream::from(expanded)
}""",
    ]

    return "\n\n// ===== NEW SYSTEMS EXAMPLE =====\n\n".join(systems_examples)


def create_rust_advanced_examples():
    """Create advanced Rust examples."""

    advanced_examples = [
        """// Type-level programming with const generics
use std::marker::PhantomData;

struct Matrix<T, const ROWS: usize, const COLS: usize> {
    data: [[T; COLS]; ROWS],
}

impl<T: Default + Copy, const ROWS: usize, const COLS: usize> Matrix<T, ROWS, COLS> {
    fn new() -> Self {
        Matrix {
            data: [[T::default(); COLS]; ROWS],
        }
    }

    fn transpose<const NEW_ROWS: usize, const NEW_COLS: usize>(self) -> Matrix<T, NEW_ROWS, NEW_COLS>
    where
        [(); NEW_ROWS]: Sized,
        [(); NEW_COLS]: Sized,
    {
        assert_eq!(ROWS, NEW_COLS);
        assert_eq!(COLS, NEW_ROWS);

        let mut result = Matrix::<T, NEW_ROWS, NEW_COLS>::new();
        for i in 0..ROWS {
            for j in 0..COLS {
                result.data[j][i] = self.data[i][j];
            }
        }
        result
    }
}

impl<T, const N: usize> Matrix<T, N, N> {
    fn is_square(&self) -> bool {
        true
    }
}""",
        """// Advanced error handling with custom error types
use std::fmt;
use std::error::Error;

#[derive(Debug)]
pub enum AppError {
    Io(std::io::Error),
    Parse(std::num::ParseIntError),
    Database(String),
    Network { code: u32, message: String },
    Custom(Box<dyn Error + Send + Sync>),
}

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AppError::Io(e) => write!(f, "IO error: {}", e),
            AppError::Parse(e) => write!(f, "Parse error: {}", e),
            AppError::Database(msg) => write!(f, "Database error: {}", msg),
            AppError::Network { code, message } => {
                write!(f, "Network error {}: {}", code, message)
            }
            AppError::Custom(e) => write!(f, "Custom error: {}", e),
        }
    }
}

impl Error for AppError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            AppError::Io(e) => Some(e),
            AppError::Parse(e) => Some(e),
            AppError::Custom(e) => Some(e.as_ref()),
            _ => None,
        }
    }
}

impl From<std::io::Error> for AppError {
    fn from(error: std::io::Error) -> Self {
        AppError::Io(error)
    }
}

impl From<std::num::ParseIntError> for AppError {
    fn from(error: std::num::ParseIntError) -> Self {
        AppError::Parse(error)
    }
}

pub type Result<T> = std::result::Result<T, AppError>;""",
        """// Zero-copy parsing with nom
use nom::{
    IResult,
    bytes::complete::{tag, take_while_m_n},
    combinator::map_res,
    sequence::tuple,
};

#[derive(Debug, PartialEq)]
pub struct Color {
    pub red: u8,
    pub green: u8,
    pub blue: u8,
}

fn from_hex(input: &str) -> Result<u8, std::num::ParseIntError> {
    u8::from_str_radix(input, 16)
}

fn is_hex_digit(c: char) -> bool {
    c.is_digit(16)
}

fn hex_primary(input: &str) -> IResult<&str, u8> {
    map_res(
        take_while_m_n(2, 2, is_hex_digit),
        from_hex
    )(input)
}

fn hex_color(input: &str) -> IResult<&str, Color> {
    let (input, _) = tag("#")(input)?;
    let (input, (red, green, blue)) = tuple((hex_primary, hex_primary, hex_primary))(input)?;

    Ok((input, Color { red, green, blue }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_color() {
        assert_eq!(
            hex_color("#2F14DF"),
            Ok(("", Color { red: 47, green: 20, blue: 223 }))
        );
    }
}""",
        """// SIMD operations with portable_simd
#![feature(portable_simd)]
use std::simd::{f32x4, SimdFloat};

pub fn dot_product_simd(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());

    let chunks = a.len() / 4;
    let remainder = a.len() % 4;

    let mut sum = f32x4::splat(0.0);

    // Process chunks of 4
    for i in 0..chunks {
        let start = i * 4;
        let a_chunk = f32x4::from_slice(&a[start..start + 4]);
        let b_chunk = f32x4::from_slice(&b[start..start + 4]);
        sum += a_chunk * b_chunk;
    }

    // Sum the SIMD vector
    let mut result = sum.reduce_sum();

    // Process remainder
    let remainder_start = chunks * 4;
    for i in 0..remainder {
        result += a[remainder_start + i] * b[remainder_start + i];
    }

    result
}

pub fn normalize_simd(values: &mut [f32]) {
    let sum = values.iter().sum::<f32>();
    let factor = f32x4::splat(1.0 / sum);

    let chunks = values.len() / 4;

    for i in 0..chunks {
        let start = i * 4;
        let chunk = f32x4::from_slice(&values[start..start + 4]);
        let normalized = chunk * factor;
        normalized.copy_to_slice(&mut values[start..start + 4]);
    }

    // Handle remainder
    for i in (chunks * 4)..values.len() {
        values[i] /= sum;
    }
}""",
    ]

    return "\n\n// ===== NEW ADVANCED EXAMPLE =====\n\n".join(advanced_examples)


def create_comprehensive_rust_dataset():
    """Create and upload comprehensive Rust training dataset."""
    print("🦀 Creating comprehensive Rust training dataset...")

    s3 = get_s3_client()

    # Combine all examples
    all_examples = []

    # Add web examples
    print("  📦 Adding web development examples...")
    all_examples.append(create_rust_web_examples())

    # Add systems examples
    print("  🔧 Adding systems programming examples...")
    all_examples.append(create_rust_systems_examples())

    # Add advanced examples
    print("  🚀 Adding advanced Rust examples...")
    all_examples.append(create_rust_advanced_examples())

    # Combine everything
    full_content = "\n\n// ===== NEW SECTION =====\n\n".join(all_examples)

    try:
        # Upload to S3
        s3.put_object(
            Bucket="mnemosyne-data",
            Key="code/rust_comprehensive_examples.rs",
            Body=full_content.encode("utf-8"),
        )

        size_mb = len(full_content.encode("utf-8")) / 1024 / 1024
        print(f"✅ Comprehensive Rust dataset uploaded ({size_mb:.1f} MB)")

        # List all Rust files
        response = s3.list_objects_v2(Bucket="mnemosyne-data", Prefix="code/")

        if "Contents" in response:
            print("\n📚 All Rust datasets now available:")
            total_rust = 0
            for obj in response["Contents"]:
                if "rust" in obj["Key"].lower() or obj["Key"].endswith(".rs"):
                    size_mb = obj["Size"] / 1024 / 1024
                    total_rust += size_mb
                    print(f"  - {obj['Key']} ({size_mb:.1f} MB)")
            print(f"\n🦀 Total Rust training data: {total_rust:.1f} MB")

    except Exception as e:
        print(f"❌ Failed to upload comprehensive dataset: {e}")


if __name__ == "__main__":
    create_comprehensive_rust_dataset()
