#!/usr/bin/env python3
"""
Create array programming language examples (K, APL, J) and stack-based language examples (Forth).
These languages have unique syntax and paradigms that are valuable for training.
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


def create_k_examples():
    """Create K programming language examples."""

    k_examples = [
        r"""/ K Language - Array operations and financial calculations
/ K reads right-to-left, with implicit iteration over arrays

/ Basic array operations
a:1 2 3 4 5                    / Create array
b:10*a                         / Multiply each element by 10
c:+/a                          / Sum reduction (sum all elements)
d:*/a                          / Product reduction
e:|a                           / Reverse array
f:&a>2                         / Indices where a>2

/ Matrix operations
m:(1 2 3;4 5 6;7 8 9)         / 3x3 matrix
mt:+m                          / Transpose
md:+/m                         / Sum each row
mc:+/'m                        / Sum each column

/ Financial calculations - moving averages
prices:100+10?5.0              / Random price data
ma3:{(+/x@(y-3)+!3)%3}[prices;]'!#prices  / 3-period moving average

/ Table operations
trades:([]time:09:30:00+!10;sym:`AAPL`GOOGL`MSFT 10?3;price:100+10?5.0;size:100*1+10?10)
vwap:trades[`price]wavg trades[`size]  / Volume-weighted average price

/ Function composition
f:{x*x}                        / Square function
g:{x+1}                        / Increment function
h:f g                          / Composition: square(increment(x))
h 5                            / Returns 36

/ Conditional operations
sign:{:[x>0;1;x<0;-1;0]}      / Signum function
abs:{:[x<0;-x;x]}             / Absolute value

/ Advanced array manipulation
partition:{[x;y](0,&y<>-1_-1,y)_x}  / Partition array x by indices in y
encode:{[b;x](1+_log[x]%log b)#b\x}  / Encode x in base b""",
        r"""/ K Language - Time series and data analysis
/ Demonstrating K's power in financial analytics

/ Generate time series data
times:09:00:00+60*!480         / 8 hours of minute bars
prices:100*1+(.0001*-480?1000)+\0  / Random walk prices
volumes:1000+1000?1000         / Random volumes

/ Calculate returns
returns:%-1+prices%(-1+#prices)#0,prices  / Percentage returns

/ Volatility calculation (standard deviation of returns)
vol:{dev x%avg x}              / Volatility function
rolling_vol:vol'returns[;!20]  / 20-period rolling volatility

/ Order book simulation
bids:([]price:99.5-0.1*!10;size:100*1+10?10)
asks:([]price:100.0+0.1*!10;size:100*1+10?10)
spread:*asks[`price]-*|bids[`price]  / Bid-ask spread

/ Group by operations
trades:([]sym:`A`B`C 100?3;price:100+100?10.0;size:100*1+100?10)
by_sym:=trades[`sym]           / Group indices by symbol
avg_price:{avg x[`price]}'trades@by_sym  / Average price by symbol

/ Correlation matrix
corr:{(x-avg x)%(dev x)*#x}    / Correlation function
data:(100?10.0;100?10.0;100?10.0)  / Three data series
corr_matrix:{corr[x;y]}'[data;]'data  / Correlation matrix

/ K idioms for common operations
uniq:{x@<x:?x}                 / Unique elements (remove duplicates)
median:{x@<x:.5*-1 0+#x}       / Median value
mode:{*>#:'=x}                 / Most frequent value""",
    ]

    return "\n\n/ ===== NEW K EXAMPLE =====\n\n".join(k_examples)


def create_apl_examples():
    """Create APL programming language examples."""

    apl_examples = [
        """⍝ APL - Array Programming Language
⍝ APL uses special symbols for operations, reading right-to-left

⍝ Basic array operations
A ← 1 2 3 4 5                  ⍝ Create vector
B ← 2 × A                      ⍝ Multiply each element by 2
C ← +/ A                       ⍝ Sum reduction
D ← ×/ A                       ⍝ Product reduction
E ← ⌽ A                        ⍝ Reverse array
F ← A > 3                      ⍝ Boolean mask where A>3

⍝ Matrix operations
M ← 3 3 ⍴ ⍳9                  ⍝ Reshape 1-9 into 3×3 matrix
MT ← ⍉ M                       ⍝ Transpose
MS ← +/ M                      ⍝ Sum each row
MC ← +⌿ M                      ⍝ Sum each column
MI ← ⌹ M                       ⍝ Matrix inverse (if exists)

⍝ Outer product and inner product
OP ← ∘.× ⍨ ⍳5                 ⍝ Multiplication table
IP ← A +.× B                   ⍝ Inner product (dot product)

⍝ Selection and indexing
G ← (A>2) / A                  ⍝ Select elements where A>2
H ← 2 4 ⌷ A                    ⍝ Select 2nd and 4th elements
I ← A[⍋A]                      ⍝ Sort A ascending

⍝ Powerful one-liners
primes ← {(~⍵∊⍵∘.×⍵)/⍵}2↓⍳    ⍝ Generate prime numbers
mean ← {(+/⍵)÷⍴⍵}              ⍝ Calculate mean
stddev ← {((+/(⍵-mean ⍵)*2)÷⍴⍵)*0.5}  ⍝ Standard deviation""",
        """⍝ APL - Advanced array manipulation
⍝ Demonstrating APL's expressive power

⍝ Nested arrays and depth
NA ← (1 2 3)(4 5)(6 7 8 9)    ⍝ Nested array
depth ← {⍬≡⍴⍴⍵:≡⍵⋄0}          ⍝ Find depth of array
flatten ← {⊃,/⍵}               ⍝ Flatten nested array

⍝ Statistical functions
data ← 20 + ?100⍴10           ⍝ Random data 20-29
histogram ← {⍺,⍥⊂⌸⍵}          ⍝ Create histogram
quartiles ← {⍵[⌈0.25 0.5 0.75×⍴⍵]}∘{⍵[⍋⍵]}  ⍝ Calculate quartiles

⍝ Matrix decomposition
correlation ← {÷∘{⍵*0.5}⍤1⊢×∘⍉⍨⍵-⍤1⊢+⌿⍵÷≢⍵}  ⍝ Correlation matrix

⍝ Text processing
words ← ' ' {⍺≠⍵}⊆⊢            ⍝ Split text into words
wordcount ← {⍴words ⍵}         ⍝ Count words
unique ← {∪⍵}                  ⍝ Unique elements
frequency ← {⍺,≢⍵}⌸            ⍝ Frequency table

⍝ Functional programming patterns
compose ← {⍺⍺ ⍵⍵ ⍵}            ⍝ Function composition
curry ← {⍺⍺∘⍵}                 ⍝ Curry (bind) right argument
converge ← {⍺⍺⍣≡⍵}             ⍝ Apply until convergence

⍝ Game of Life in APL
life ← {⊃1 ⍵∨.∧3 4=+/,¯1 0 1∘.⊖¯1 0 1∘.⌽⊂⍵}  ⍝ Next generation
glider ← 5 5⍴0 1 0 0 0 0 0 1 0 0 1 1 1 0 0 0 0 0 0 0 0 0 0 0 0
evolution ← {life⍣⍵⊢glider}    ⍝ Evolve for n generations""",
    ]

    return "\n\n⍝ ===== NEW APL EXAMPLE =====\n\n".join(apl_examples)


def create_j_examples():
    """Create J programming language examples."""

    j_examples = [
        """NB. J Language - Modern APL descendant
NB. J uses ASCII characters instead of APL symbols

NB. Basic array operations
a =: 1 2 3 4 5                 NB. Create array
b =: 2 * a                     NB. Multiply each by 2
c =: +/ a                      NB. Sum reduction
d =: */ a                      NB. Product reduction
e =: |. a                      NB. Reverse array
f =: a > 3                     NB. Boolean mask

NB. Matrix operations
m =: 3 3 $ i. 9                NB. Reshape 0-8 into 3x3
mt =: |: m                     NB. Transpose
ms =: +/"1 m                   NB. Sum each row
mc =: +/ m                     NB. Sum each column

NB. Function definition
mean =: +/ % #                 NB. Sum divided by count
stdev =: (+/ % #)&.:*:@:(-mean)  NB. Standard deviation

NB. Hooks and forks (tacit programming)
avg =: +/ % #                  NB. Fork: (sum) divided-by (count)
double =: +:                   NB. Double
increment =: >:                NB. Increment
diff =: ] - [                  NB. Difference

NB. Selection and filtering
gt3 =: (#~ (>&3))              NB. Select elements > 3
evens =: (#~ (0&=@:(2&|)))     NB. Select even numbers

NB. Sorting and grading
sort_asc =: /:~                NB. Sort ascending
sort_desc =: \:~               NB. Sort descending
grade_up =: /:                 NB. Grade up (indices for sort)""",
        """NB. J Language - Advanced array manipulation
NB. Demonstrating J's unique features

NB. Rank and axes manipulation
sum_rows =: +/"1               NB. Sum along rows (rank 1)
sum_cols =: +/"2               NB. Sum along columns
outer_prod =: */ @ (, @ {:)    NB. Outer product

NB. Box operations (nested arrays)
nested =: 1 2 3 ; 4 5 ; 6 7 8 9  NB. Boxed arrays
unbox =: >                     NB. Open/unbox
each =: &.>                    NB. Apply to each box
raze =: ; @ (,. each)          NB. Flatten boxes

NB. Adverbs and conjunctions
power =: ^:                    NB. Power conjunction
scan =: /\                     NB. Scan (prefix)
converge =: ^:_                NB. Iterate to convergence
under =: &.                    NB. Under (dual)

NB. Fibonacci sequence
fib =: (] , +/@:(_2&{.))^:     NB. Fibonacci generator
fibs =: fib^:(i.20) 0 1        NB. First 20 Fibonacci numbers

NB. Matrix operations
dot =: +/ . *                  NB. Dot product
mmul =: +/ . *                 NB. Matrix multiplication
det =: -/ . *                  NB. Determinant

NB. Statistical functions
median =: -:@:((<.@:-:)+(>.@:-:))@:# {/:~
mode =: 0 { \:~ (#/.~)
variance =: (+/@:*:@:(] - mean)) % #

NB. Functional programming
compose =: @                   NB. Function composition
hook =: ([ F ])                NB. Hook pattern
fork =: ([ F G)                NB. Fork pattern
cap =: [: F G                  NB. Cap (composition)""",
    ]

    return "\n\nNB. ===== NEW J EXAMPLE =====\n\n".join(j_examples)


def create_forth_examples():
    """Create Forth programming language examples."""

    forth_examples = [
        r"""\\ Forth - Stack-based programming language
\\ Everything operates on a stack, postfix notation

\\ Basic stack operations
: demo-stack ( -- )
    5 3 +              \\ Push 5, push 3, add: leaves 8
    dup                \\ Duplicate top: 8 8
    2 *                \\ Multiply by 2: 8 16
    swap               \\ Swap top two: 16 8
    over               \\ Copy second: 16 8 16
    rot                \\ Rotate three: 8 16 16
    drop drop drop ;   \\ Clean up stack

\\ Defining words (functions)
: square ( n -- n^2 )  dup * ;
: cube ( n -- n^3 )    dup dup * * ;
: factorial ( n -- n! )
    dup 1 > if
        dup 1- recurse *
    else
        drop 1
    then ;

\\ Variables and constants
variable counter
10 constant MAX-SIZE
: init-counter ( -- )  0 counter ! ;
: increment ( -- )     counter @ 1+ counter ! ;
: show-counter ( -- )  counter @ . ;

\\ Loops and control structures
: count-to ( n -- )
    1+ 1 do
        i .
    loop ;

\\ Array manipulation
create my-array 10 cells allot  \\ Array of 10 cells
: array-init ( -- )
    10 0 do
        i i cells my-array + !
    loop ;

: array-sum ( -- sum )
    0                          \\ Initial sum
    10 0 do
        i cells my-array + @   \\ Get array[i]
        +                      \\ Add to sum
    loop ;""",
        r"""\\ Forth - Advanced control flow and data structures
\\ Demonstrating Forth's unique features

\\ Case statement implementation
: digit-name ( n -- )
    case
        0 of ." zero" endof
        1 of ." one" endof
        2 of ." two" endof
        3 of ." three" endof
        4 of ." four" endof
        5 of ." five" endof
        ." not a digit"
    endcase ;

\\ Exception handling
: safe-divide ( n1 n2 -- n3 )
    dup 0= if
        drop drop
        abort" Division by zero!"
    then
    / ;

\\ Linked list implementation
0 constant nil
: node-size ( -- n ) 2 cells ;
: node-alloc ( -- addr ) node-size allocate throw ;

: node-data@ ( node -- data ) @ ;
: node-data! ( data node -- ) ! ;
: node-next@ ( node -- next ) cell+ @ ;
: node-next! ( next node -- ) cell+ ! ;

: list-prepend ( data list -- new-list )
    node-alloc >r
    r@ node-next!
    r@ node-data!
    r> ;

: list-length ( list -- n )
    0 swap
    begin dup nil <> while
        swap 1+ swap
        node-next@
    repeat drop ;

\\ Stack manipulation words
: -rot ( a b c -- c a b )  rot rot ;
: nip ( a b -- b )         swap drop ;
: tuck ( a b -- b a b )    swap over ;

\\ Quadratic formula calculator
: quadratic ( a b c x -- result )
    >r                 \\ Save x on return stack
    r@ dup *           \\ x^2
    swap               \\ Put a on top
    *                  \\ a*x^2
    r@ rot             \\ Get x and b
    *                  \\ b*x
    +                  \\ a*x^2 + b*x
    +                  \\ a*x^2 + b*x + c
    r> drop ;          \\ Clean return stack""",
    ]

    return "\n\n\\ ===== NEW FORTH EXAMPLE =====\n\n".join(forth_examples)


def main():
    """Create and upload array and stack language examples."""
    print("🌐 Creating array programming and stack-based language examples...")

    s3 = get_s3_client()

    # Create examples for each language
    languages = [
        ("k", create_k_examples(), "K (array programming)"),
        ("apl", create_apl_examples(), "APL (array programming)"),
        ("j", create_j_examples(), "J (array programming)"),
        ("forth", create_forth_examples(), "Forth (stack-based)"),
    ]

    total_size = 0

    for lang_name, content, description in languages:
        try:
            filename = f"code/{lang_name}_examples.{lang_name}"
            s3.put_object(
                Bucket="mnemosyne-data",
                Key=filename,
                Body=content.encode("utf-8"),
            )

            size_mb = len(content.encode("utf-8")) / 1024 / 1024
            total_size += size_mb
            print(f"✅ {description} uploaded: {filename} ({size_mb:.2f} MB)")

        except Exception as e:
            print(f"❌ Failed to upload {lang_name}: {e}")

    print(f"\n🎯 Total exotic languages added: {total_size:.2f} MB")
    print("🎉 Enhanced multilingual code dataset expansion complete!")


if __name__ == "__main__":
    main()
