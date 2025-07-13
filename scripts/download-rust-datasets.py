#!/usr/bin/env python3
"""
Download Rust code datasets for Mnemosyne training.

This script specifically targets Rust programming language datasets
to enhance the model's understanding of systems programming patterns.
"""

import json
import os
from pathlib import Path

import boto3
from datasets import load_dataset
from tqdm import tqdm


def get_s3_client():
    """Get S3 client for SeaweedFS."""
    return boto3.client(
        "s3",
        endpoint_url=os.environ.get("S3_ENDPOINT_URL", "http://<gpu-host>:31040"),
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "admin"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "admin_secret"),
    )


def download_rust_from_the_stack():
    """Download Rust code from The Stack dataset."""
    print("\n🦀 Downloading Rust code from The Stack...")

    s3 = get_s3_client()

    try:
        # The Stack has high-quality code samples
        dataset = load_dataset(
            "bigcode/the-stack-dedup",
            data_dir="data/rust",
            split="train[:20000]",  # Get 20k Rust examples
            streaming=False,
        )

        rust_codes = []
        for example in tqdm(dataset, desc="Processing Rust files"):
            content = example.get("content", "")
            if len(content) > 200:  # Skip very small files
                # Add file path as comment for context
                file_path = example.get("max_stars_repo_path", "unknown")
                rust_codes.append(f"// File: {file_path}\n{content}")

        if rust_codes:
            # Upload to S3
            content = "\n\n// ===== NEW RUST FILE =====\n\n".join(rust_codes)
            s3.put_object(
                Bucket="mnemosyne-data",
                Key="code/rust_the_stack.rs",
                Body=content.encode("utf-8"),
            )

            size_mb = len(content.encode("utf-8")) / 1024 / 1024
            print(f"✅ The Stack Rust uploaded ({size_mb:.1f} MB, {len(rust_codes)} files)")
            return True

    except Exception as e:
        print(f"❌ The Stack download failed: {e}")
        return False


def download_rust_github_repos():
    """Download Rust code from popular GitHub repositories."""
    print("\n🐙 Downloading Rust from GitHub repositories...")

    s3 = get_s3_client()

    try:
        # Try CodeSearchNet dataset which has Rust code
        dataset = load_dataset("code_search_net", "rust", split="train[:10000]")  # Get 10k examples

        rust_codes = []
        for example in tqdm(dataset, desc="Processing Rust examples"):
            code = example.get("code", "")
            if len(code) > 100:
                # Add function documentation as context
                docstring = example.get("docstring", "")
                if docstring:
                    rust_codes.append(f"/// {docstring}\n{code}")
                else:
                    rust_codes.append(code)

        if rust_codes:
            content = "\n\n// ===== NEW FUNCTION =====\n\n".join(rust_codes)
            s3.put_object(
                Bucket="mnemosyne-data",
                Key="code/rust_codesearchnet.rs",
                Body=content.encode("utf-8"),
            )

            size_mb = len(content.encode("utf-8")) / 1024 / 1024
            print(f"✅ CodeSearchNet Rust uploaded ({size_mb:.1f} MB, {len(rust_codes)} functions)")
            return True

    except Exception as e:
        print(f"❌ CodeSearchNet failed: {e}")

    # Alternative: Try rust-code dataset
    try:
        print("\n  Trying alternative Rust dataset...")
        dataset = load_dataset(
            "codeparrot/github-code", streaming=True, split="train", languages=["Rust"]
        )

        rust_codes = []
        count = 0

        for example in dataset:
            if count >= 10000:  # Limit to 10k examples
                break

            # Check if it's Rust code
            if example.get("language", "").lower() == "rust":
                code = example.get("code", "")
                if len(code) > 200:
                    rust_codes.append(code)
                    count += 1

                    if count % 500 == 0:
                        print(f"    Collected {count} Rust files...")

        if rust_codes:
            content = "\n\n// ===== NEW RUST FILE =====\n\n".join(rust_codes)
            s3.put_object(
                Bucket="mnemosyne-data",
                Key="code/rust_github_code.rs",
                Body=content.encode("utf-8"),
            )

            size_mb = len(content.encode("utf-8")) / 1024 / 1024
            print(f"✅ GitHub Rust code uploaded ({size_mb:.1f} MB, {len(rust_codes)} files)")
            return True

    except Exception as e:
        print(f"⚠️ GitHub code alternative failed: {e}")

    return False


def download_rust_exercises():
    """Download Rust exercises and learning materials."""
    print("\n📚 Downloading Rust exercises and examples...")

    s3 = get_s3_client()

    # Rust by Example patterns
    rust_examples = [
        """// Ownership example
fn main() {
    let s1 = String::from("hello");
    let s2 = s1;  // s1 is moved to s2

    // println!("{}", s1); // This would error
    println!("{}", s2);
}""",
        """// Borrowing and references
fn calculate_length(s: &String) -> usize {
    s.len()
}

fn main() {
    let s1 = String::from("hello");
    let len = calculate_length(&s1);
    println!("The length of '{}' is {}.", s1, len);
}""",
        """// Pattern matching
enum Message {
    Quit,
    Move { x: i32, y: i32 },
    Write(String),
    ChangeColor(i32, i32, i32),
}

fn process_message(msg: Message) {
    match msg {
        Message::Quit => println!("Quit"),
        Message::Move { x, y } => println!("Move to ({}, {})", x, y),
        Message::Write(text) => println!("Text: {}", text),
        Message::ChangeColor(r, g, b) => println!("RGB: ({}, {}, {})", r, g, b),
    }
}""",
        """// Error handling with Result
use std::fs::File;
use std::io::{self, Read};

fn read_file_contents(path: &str) -> Result<String, io::Error> {
    let mut file = File::open(path)?;
    let mut contents = String::new();
    file.read_to_string(&mut contents)?;
    Ok(contents)
}

fn main() {
    match read_file_contents("test.txt") {
        Ok(contents) => println!("File contents: {}", contents),
        Err(error) => println!("Error reading file: {}", error),
    }
}""",
        """// Traits and generics
trait Summary {
    fn summarize(&self) -> String;
}

struct Article {
    headline: String,
    content: String,
}

impl Summary for Article {
    fn summarize(&self) -> String {
        format!("{}: {}", self.headline, &self.content[..50])
    }
}

fn notify<T: Summary>(item: &T) {
    println!("Breaking news! {}", item.summarize());
}""",
        """// Lifetimes
fn longest<'a>(x: &'a str, y: &'a str) -> &'a str {
    if x.len() > y.len() {
        x
    } else {
        y
    }
}

fn main() {
    let string1 = String::from("long string");
    let result;
    {
        let string2 = String::from("xyz");
        result = longest(string1.as_str(), string2.as_str());
        println!("The longest string is {}", result);
    }
}""",
        """// Async/await example
use tokio::time::{sleep, Duration};

async fn fetch_data(id: u32) -> String {
    sleep(Duration::from_millis(100)).await;
    format!("Data for ID: {}", id)
}

#[tokio::main]
async fn main() {
    let future1 = fetch_data(1);
    let future2 = fetch_data(2);

    let (result1, result2) = tokio::join!(future1, future2);
    println!("{}", result1);
    println!("{}", result2);
}""",
        """// Iterator and closures
fn main() {
    let numbers = vec![1, 2, 3, 4, 5];

    let squared: Vec<i32> = numbers
        .iter()
        .map(|x| x * x)
        .filter(|x| x % 2 == 0)
        .collect();

    println!("Squared even numbers: {:?}", squared);

    let sum: i32 = numbers.iter().sum();
    println!("Sum: {}", sum);
}""",
        """// Smart pointers
use std::rc::Rc;
use std::cell::RefCell;

#[derive(Debug)]
struct Node {
    value: i32,
    children: RefCell<Vec<Rc<Node>>>,
}

fn main() {
    let leaf = Rc::new(Node {
        value: 3,
        children: RefCell::new(vec![]),
    });

    let branch = Rc::new(Node {
        value: 5,
        children: RefCell::new(vec![Rc::clone(&leaf)]),
    });

    println!("leaf: {:?}", leaf);
    println!("branch: {:?}", branch);
}""",
        """// Macros
macro_rules! vec_of_strings {
    ($($x:expr),*) => {
        vec![$($x.to_string()),*]
    };
}

macro_rules! create_function {
    ($func_name:ident) => {
        fn $func_name() {
            println!("Function {:?} called", stringify!($func_name));
        }
    };
}

fn main() {
    let v = vec_of_strings!["hello", "world", "rust"];
    println!("{:?}", v);

    create_function!(foo);
    create_function!(bar);

    foo();
    bar();
}""",
    ]

    try:
        # Combine all examples
        content = "\n\n// ===== NEW EXAMPLE =====\n\n".join(rust_examples)

        s3.put_object(
            Bucket="mnemosyne-data",
            Key="code/rust_examples_patterns.rs",
            Body=content.encode("utf-8"),
        )

        size_mb = len(content.encode("utf-8")) / 1024 / 1024
        print(f"✅ Rust examples uploaded ({size_mb:.1f} MB, {len(rust_examples)} examples)")
        return True

    except Exception as e:
        print(f"❌ Failed to upload Rust examples: {e}")
        return False


def download_rust_algorithms():
    """Download Rust implementations of common algorithms."""
    print("\n🔧 Creating Rust algorithm implementations...")

    s3 = get_s3_client()

    algorithms = [
        """// Binary search implementation
fn binary_search<T: Ord>(arr: &[T], target: &T) -> Option<usize> {
    let mut left = 0;
    let mut right = arr.len();

    while left < right {
        let mid = left + (right - left) / 2;
        match arr[mid].cmp(target) {
            std::cmp::Ordering::Equal => return Some(mid),
            std::cmp::Ordering::Less => left = mid + 1,
            std::cmp::Ordering::Greater => right = mid,
        }
    }
    None
}""",
        """// Quick sort implementation
fn quicksort<T: Ord>(arr: &mut [T]) {
    if arr.len() <= 1 {
        return;
    }

    let pivot_index = partition(arr);
    let (left, right) = arr.split_at_mut(pivot_index);
    quicksort(left);
    quicksort(&mut right[1..]);
}

fn partition<T: Ord>(arr: &mut [T]) -> usize {
    let len = arr.len();
    let pivot_index = len / 2;
    arr.swap(pivot_index, len - 1);

    let mut i = 0;
    for j in 0..len - 1 {
        if arr[j] <= arr[len - 1] {
            arr.swap(i, j);
            i += 1;
        }
    }
    arr.swap(i, len - 1);
    i
}""",
        """// Depth-first search on a graph
use std::collections::{HashMap, HashSet};

type Graph = HashMap<u32, Vec<u32>>;

fn dfs(graph: &Graph, start: u32, visited: &mut HashSet<u32>) {
    visited.insert(start);
    println!("Visiting node: {}", start);

    if let Some(neighbors) = graph.get(&start) {
        for &neighbor in neighbors {
            if !visited.contains(&neighbor) {
                dfs(graph, neighbor, visited);
            }
        }
    }
}""",
        """// Dynamic programming - Fibonacci with memoization
use std::collections::HashMap;

struct Fibonacci {
    cache: HashMap<u64, u64>,
}

impl Fibonacci {
    fn new() -> Self {
        Fibonacci {
            cache: HashMap::new(),
        }
    }

    fn calculate(&mut self, n: u64) -> u64 {
        if n <= 1 {
            return n;
        }

        if let Some(&result) = self.cache.get(&n) {
            return result;
        }

        let result = self.calculate(n - 1) + self.calculate(n - 2);
        self.cache.insert(n, result);
        result
    }
}""",
        """// Trie data structure for string operations
#[derive(Default)]
struct TrieNode {
    children: HashMap<char, Box<TrieNode>>,
    is_end_of_word: bool,
}

struct Trie {
    root: TrieNode,
}

impl Trie {
    fn new() -> Self {
        Trie {
            root: TrieNode::default(),
        }
    }

    fn insert(&mut self, word: &str) {
        let mut current = &mut self.root;

        for ch in word.chars() {
            current = current.children
                .entry(ch)
                .or_insert_with(|| Box::new(TrieNode::default()));
        }
        current.is_end_of_word = true;
    }

    fn search(&self, word: &str) -> bool {
        let mut current = &self.root;

        for ch in word.chars() {
            match current.children.get(&ch) {
                Some(node) => current = node,
                None => return false,
            }
        }
        current.is_end_of_word
    }
}""",
        """// LRU Cache implementation
use std::collections::{HashMap, VecDeque};

struct LRUCache<K: Clone + Eq + std::hash::Hash, V> {
    capacity: usize,
    cache: HashMap<K, V>,
    order: VecDeque<K>,
}

impl<K: Clone + Eq + std::hash::Hash, V> LRUCache<K, V> {
    fn new(capacity: usize) -> Self {
        LRUCache {
            capacity,
            cache: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&mut self, key: &K) -> Option<&V> {
        if self.cache.contains_key(key) {
            // Move to front
            self.order.retain(|k| k != key);
            self.order.push_front(key.clone());
            self.cache.get(key)
        } else {
            None
        }
    }

    fn put(&mut self, key: K, value: V) {
        if self.cache.contains_key(&key) {
            self.order.retain(|k| k != &key);
        } else if self.cache.len() >= self.capacity {
            if let Some(lru_key) = self.order.pop_back() {
                self.cache.remove(&lru_key);
            }
        }

        self.order.push_front(key.clone());
        self.cache.insert(key, value);
    }
}""",
    ]

    try:
        content = "\n\n// ===== NEW ALGORITHM =====\n\n".join(algorithms)

        s3.put_object(
            Bucket="mnemosyne-data",
            Key="code/rust_algorithms.rs",
            Body=content.encode("utf-8"),
        )

        size_mb = len(content.encode("utf-8")) / 1024 / 1024
        print(f"✅ Rust algorithms uploaded ({size_mb:.1f} MB, {len(algorithms)} algorithms)")
        return True

    except Exception as e:
        print(f"❌ Failed to upload algorithms: {e}")
        return False


def list_rust_datasets():
    """List all Rust datasets in storage."""
    print("\n📋 Listing Rust datasets...")

    s3 = get_s3_client()

    try:
        response = s3.list_objects_v2(Bucket="mnemosyne-data", Prefix="code/")

        rust_files = []
        total_rust_size = 0

        if "Contents" in response:
            for obj in response["Contents"]:
                if "rust" in obj["Key"].lower() or obj["Key"].endswith(".rs"):
                    size_mb = obj["Size"] / 1024 / 1024
                    rust_files.append((obj["Key"], size_mb))
                    total_rust_size += size_mb

        if rust_files:
            print("\n🦀 Rust datasets available:")
            for key, size in rust_files:
                print(f"  - {key} ({size:.1f} MB)")
            print(f"\n  Total Rust data: {total_rust_size:.1f} MB")
        else:
            print("  No Rust datasets found")

    except Exception as e:
        print(f"❌ Failed to list datasets: {e}")


def main():
    """Download all Rust datasets."""
    print("🦀 Rust Dataset Downloader for Mnemosyne")
    print("=" * 50)

    success_count = 0

    # Try various Rust data sources
    if download_rust_from_the_stack():
        success_count += 1

    if download_rust_github_repos():
        success_count += 1

    if download_rust_exercises():
        success_count += 1

    if download_rust_algorithms():
        success_count += 1

    # List what we have
    list_rust_datasets()

    if success_count > 0:
        print(f"\n✅ Successfully downloaded {success_count} Rust dataset(s)!")
    else:
        print("\n⚠️ No Rust datasets could be downloaded. Check dataset availability.")


if __name__ == "__main__":
    main()
