#!/usr/bin/env python3
"""
Create functional and logic programming language examples (Erlang, Prolog, Elixir).
These languages represent different paradigms: actor model, logic programming, and functional.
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


def create_erlang_examples():
    """Create Erlang programming language examples."""

    erlang_examples = [
        """% Erlang - Actor Model and Concurrent Programming
% Erlang uses lightweight processes and message passing

% Basic functions and pattern matching
-module(math_utils).
-export([factorial/1, fibonacci/1, gcd/2, sum_list/1]).

% Factorial with tail recursion
factorial(N) -> factorial(N, 1).
factorial(0, Acc) -> Acc;
factorial(N, Acc) when N > 0 -> factorial(N-1, N*Acc).

% Fibonacci sequence
fibonacci(0) -> 0;
fibonacci(1) -> 1;
fibonacci(N) when N > 1 -> fibonacci(N-1) + fibonacci(N-2).

% Greatest common divisor using Euclidean algorithm
gcd(A, 0) -> A;
gcd(A, B) -> gcd(B, A rem B).

% Sum elements in a list
sum_list([]) -> 0;
sum_list([H|T]) -> H + sum_list(T).

% List operations with comprehensions
squares(N) -> [X*X || X <- lists:seq(1, N)].
evens(List) -> [X || X <- List, X rem 2 =:= 0].
filter_positive(List) -> [X || X <- List, X > 0].""",
        """% Erlang - Process Communication and Supervision
% Demonstrating OTP (Open Telecom Platform) patterns

-module(bank_account).
-behaviour(gen_server).
-export([start_link/1, deposit/2, withdraw/2, balance/1, stop/1]).
-export([init/1, handle_call/3, handle_cast/2, handle_info/2, terminate/2, code_change/3]).

% Client API
start_link(InitialBalance) ->
    gen_server:start_link(?MODULE, InitialBalance, []).

deposit(Pid, Amount) when Amount > 0 ->
    gen_server:call(Pid, {deposit, Amount}).

withdraw(Pid, Amount) when Amount > 0 ->
    gen_server:call(Pid, {withdraw, Amount}).

balance(Pid) ->
    gen_server:call(Pid, balance).

stop(Pid) ->
    gen_server:stop(Pid).

% Server callbacks
init(InitialBalance) ->
    {ok, InitialBalance}.

handle_call({deposit, Amount}, _From, Balance) ->
    NewBalance = Balance + Amount,
    {reply, {ok, NewBalance}, NewBalance};

handle_call({withdraw, Amount}, _From, Balance) when Amount =< Balance ->
    NewBalance = Balance - Amount,
    {reply, {ok, NewBalance}, NewBalance};

handle_call({withdraw, _Amount}, _From, Balance) ->
    {reply, {error, insufficient_funds}, Balance};

handle_call(balance, _From, Balance) ->
    {reply, {ok, Balance}, Balance}.

handle_cast(_Msg, State) -> {noreply, State}.
handle_info(_Info, State) -> {noreply, State}.
terminate(_Reason, _State) -> ok.
code_change(_OldVsn, State, _Extra) -> {ok, State}.""",
        """% Erlang - Distributed Systems and Fault Tolerance
% Node communication and error handling

-module(distributed_counter).
-export([start/0, increment/1, decrement/1, get_value/1, sync_nodes/1]).

% Start counter on multiple nodes
start() ->
    Nodes = [node() | nodes()],
    Counters = [{Node, spawn(Node, fun() -> counter_loop(0) end)} || Node <- Nodes],
    register(counter_manager, spawn(fun() -> manager_loop(Counters) end)).

% Counter process loop
counter_loop(Value) ->
    receive
        {increment, From} ->
            NewValue = Value + 1,
            From ! {ok, NewValue},
            counter_loop(NewValue);
        {decrement, From} ->
            NewValue = Value - 1,
            From ! {ok, NewValue},
            counter_loop(NewValue);
        {get_value, From} ->
            From ! {ok, Value},
            counter_loop(Value);
        {set_value, NewValue, From} ->
            From ! ok,
            counter_loop(NewValue);
        stop ->
            ok
    end.

% Manager coordinates distributed counters
manager_loop(Counters) ->
    receive
        {increment, From} ->
            [{_, Pid}|_] = Counters,
            Pid ! {increment, self()},
            receive {ok, Value} -> From ! {ok, Value} end,
            sync_all(Counters, Value),
            manager_loop(Counters);
        {get_global_sum, From} ->
            Values = [get_counter_value(Pid) || {_, Pid} <- Counters],
            Sum = lists:sum(Values),
            From ! {ok, Sum},
            manager_loop(Counters)
    end.

% Synchronize all nodes
sync_all(Counters, Value) ->
    [Pid ! {set_value, Value, self()} || {_, Pid} <- Counters],
    [receive ok -> ok end || _ <- Counters].

get_counter_value(Pid) ->
    Pid ! {get_value, self()},
    receive {ok, Value} -> Value end.""",
    ]

    return "\n\n% ===== NEW ERLANG EXAMPLE =====\n\n".join(erlang_examples)


def create_prolog_examples():
    """Create Prolog programming language examples."""

    prolog_examples = [
        """% Prolog - Logic Programming and Knowledge Representation
% Facts, rules, and queries for family relationships

% Facts about family relationships
parent(tom, bob).
parent(tom, liz).
parent(bob, ann).
parent(bob, pat).
parent(pat, jim).
parent(liz, bill).

male(tom).
male(bob).
male(jim).
male(bill).

female(liz).
female(ann).
female(pat).

% Rules for derived relationships
father(X, Y) :- parent(X, Y), male(X).
mother(X, Y) :- parent(X, Y), female(X).

grandparent(X, Z) :- parent(X, Y), parent(Y, Z).
grandfather(X, Z) :- grandparent(X, Z), male(X).
grandmother(X, Z) :- grandparent(X, Z), female(X).

sibling(X, Y) :- parent(Z, X), parent(Z, Y), X \\= Y.
brother(X, Y) :- sibling(X, Y), male(X).
sister(X, Y) :- sibling(X, Y), female(X).

ancestor(X, Y) :- parent(X, Y).
ancestor(X, Y) :- parent(X, Z), ancestor(Z, Y).

% Query examples:
% ?- father(tom, bob).        % Is tom the father of bob?
% ?- mother(X, ann).          % Who is the mother of ann?
% ?- grandparent(tom, jim).   % Is tom a grandparent of jim?
% ?- ancestor(tom, X).        % Who are all of tom's descendants?""",
        """% Prolog - List Processing and Recursion
% Advanced list manipulation and mathematical operations

% List membership
member(X, [X|_]).
member(X, [_|T]) :- member(X, T).

% List concatenation
append([], L, L).
append([H|T1], L2, [H|T3]) :- append(T1, L2, T3).

% List length
length([], 0).
length([_|T], N) :- length(T, N1), N is N1 + 1.

% Reverse a list
reverse(List, Reversed) :- reverse(List, [], Reversed).
reverse([], Acc, Acc).
reverse([H|T], Acc, Reversed) :- reverse(T, [H|Acc], Reversed).

% Quick sort implementation
quicksort([], []).
quicksort([H|T], Sorted) :-
    partition(H, T, Less, Greater),
    quicksort(Less, SortedLess),
    quicksort(Greater, SortedGreater),
    append(SortedLess, [H|SortedGreater], Sorted).

partition(_, [], [], []).
partition(Pivot, [H|T], [H|Less], Greater) :-
    H =< Pivot,
    partition(Pivot, T, Less, Greater).
partition(Pivot, [H|T], Less, [H|Greater]) :-
    H > Pivot,
    partition(Pivot, T, Less, Greater).

% Mathematical operations
factorial(0, 1).
factorial(N, F) :- N > 0, N1 is N - 1, factorial(N1, F1), F is N * F1.

fibonacci(0, 0).
fibonacci(1, 1).
fibonacci(N, F) :-
    N > 1,
    N1 is N - 1,
    N2 is N - 2,
    fibonacci(N1, F1),
    fibonacci(N2, F2),
    F is F1 + F2.""",
        """% Prolog - Graph Theory and Search Algorithms
% Representing and searching graphs

% Graph representation using edges
edge(a, b).
edge(b, c).
edge(b, d).
edge(c, e).
edge(d, e).
edge(e, f).
edge(a, g).
edge(g, h).
edge(h, f).

% Bidirectional edges
connected(X, Y) :- edge(X, Y).
connected(X, Y) :- edge(Y, X).

% Path finding - simple path between two nodes
path(X, Y, [X, Y]) :- connected(X, Y).
path(X, Y, [X|Path]) :-
    connected(X, Z),
    Z \\= Y,
    path(Z, Y, Path),
    \\+ member(X, Path).

% Depth-first search
dfs(Start, Goal, Path) :- dfs(Start, Goal, [Start], Path).

dfs(Goal, Goal, Visited, Path) :- reverse(Visited, Path).
dfs(Current, Goal, Visited, Path) :-
    connected(Current, Next),
    \\+ member(Next, Visited),
    dfs(Next, Goal, [Next|Visited], Path).

% Breadth-first search
bfs(Start, Goal, Path) :- bfs([[Start]], Goal, Path).

bfs([[Goal|Rest]|_], Goal, Path) :- reverse([Goal|Rest], Path).
bfs([CurrentPath|Paths], Goal, FinalPath) :-
    CurrentPath = [CurrentNode|_],
    findall([Next|CurrentPath],
           (connected(CurrentNode, Next), \\+ member(Next, CurrentPath)),
           NewPaths),
    append(Paths, NewPaths, UpdatedPaths),
    bfs(UpdatedPaths, Goal, FinalPath).

% Graph coloring problem
color(red).
color(green).
color(blue).

% Different colors for adjacent nodes
different_colors(Node1, Node2) :-
    color(Color1),
    color(Color2),
    Color1 \\= Color2,
    assign_color(Node1, Color1),
    assign_color(Node2, Color2).

% N-Queens problem
queens(N, Queens) :-
    range(1, N, Rows),
    permutation(Rows, Queens),
    safe(Queens).

safe([]).
safe([Q|Qs]) :- safe(Qs), no_attack(Q, Qs, 1).

no_attack(_, [], _).
no_attack(Q, [Q1|Qs], Dist) :-
    Q =\\= Q1,
    abs(Q - Q1) =\\= Dist,
    Dist1 is Dist + 1,
    no_attack(Q, Qs, Dist1).

range(N, N, [N]).
range(M, N, [M|Range]) :- M < N, M1 is M + 1, range(M1, N, Range).""",
    ]

    return "\n\n% ===== NEW PROLOG EXAMPLE =====\n\n".join(prolog_examples)


def create_elixir_examples():
    """Create Elixir programming language examples."""

    elixir_examples = [
        '''# Elixir - Functional Programming and Pattern Matching
# Modern functional language on the Erlang VM (BEAM)

defmodule MathUtils do
  @moduledoc """
  Basic mathematical operations demonstrating Elixir features
  """

  # Pattern matching and guards
  def factorial(0), do: 1
  def factorial(n) when n > 0 do
    n * factorial(n - 1)
  end

  # Tail-call optimized version
  def factorial_tail(n), do: factorial_tail(n, 1)
  defp factorial_tail(0, acc), do: acc
  defp factorial_tail(n, acc) when n > 0 do
    factorial_tail(n - 1, n * acc)
  end

  # Fibonacci with memoization using Agent
  def start_fib_cache do
    Agent.start_link(fn -> %{0 => 0, 1 => 1} end, name: :fib_cache)
  end

  def fibonacci(n) do
    case Agent.get(:fib_cache, &Map.get(&1, n)) do
      nil ->
        result = fibonacci(n - 1) + fibonacci(n - 2)
        Agent.update(:fib_cache, &Map.put(&1, n, result))
        result
      cached -> cached
    end
  end

  # Working with collections
  def sum_of_squares(list) do
    list
    |> Enum.map(&(&1 * &1))
    |> Enum.sum()
  end

  def filter_and_transform(list, predicate, transformer) do
    list
    |> Enum.filter(predicate)
    |> Enum.map(transformer)
  end
end''',
        """# Elixir - GenServer and OTP Patterns
# Building fault-tolerant concurrent systems

defmodule BankAccount do
  use GenServer

  # Client API
  def start_link(initial_balance) do
    GenServer.start_link(__MODULE__, initial_balance)
  end

  def deposit(pid, amount) when amount > 0 do
    GenServer.call(pid, {:deposit, amount})
  end

  def withdraw(pid, amount) when amount > 0 do
    GenServer.call(pid, {:withdraw, amount})
  end

  def balance(pid) do
    GenServer.call(pid, :balance)
  end

  def transfer(from_pid, to_pid, amount) when amount > 0 do
    with {:ok, _} <- withdraw(from_pid, amount),
         {:ok, _} <- deposit(to_pid, amount) do
      {:ok, :transferred}
    else
      error -> error
    end
  end

  # Server callbacks
  @impl true
  def init(initial_balance) do
    {:ok, initial_balance}
  end

  @impl true
  def handle_call({:deposit, amount}, _from, balance) do
    new_balance = balance + amount
    {:reply, {:ok, new_balance}, new_balance}
  end

  @impl true
  def handle_call({:withdraw, amount}, _from, balance) when amount <= balance do
    new_balance = balance - amount
    {:reply, {:ok, new_balance}, new_balance}
  end

  @impl true
  def handle_call({:withdraw, _amount}, _from, balance) do
    {:reply, {:error, :insufficient_funds}, balance}
  end

  @impl true
  def handle_call(:balance, _from, balance) do
    {:reply, {:ok, balance}, balance}
  end
end

# Supervisor for bank accounts
defmodule BankSupervisor do
  use Supervisor

  def start_link(_) do
    Supervisor.start_link(__MODULE__, :ok, name: __MODULE__)
  end

  @impl true
  def init(:ok) do
    children = [
      # Worker processes would be added dynamically
    ]

    Supervisor.init(children, strategy: :one_for_one)
  end

  def create_account(initial_balance) do
    child_spec = %{
      id: BankAccount,
      start: {BankAccount, :start_link, [initial_balance]},
      type: :worker,
      restart: :temporary
    }

    Supervisor.start_child(__MODULE__, child_spec)
  end
end""",
        '''# Elixir - Advanced Features: Streams, Protocols, and Macros
# Demonstrating lazy evaluation and metaprogramming

defmodule StreamProcessing do
  @moduledoc """
  Lazy evaluation and infinite streams
  """

  # Generate infinite stream of Fibonacci numbers
  def fibonacci_stream do
    Stream.unfold({0, 1}, fn {a, b} -> {a, {b, a + b}} end)
  end

  # Process large files lazily
  def process_large_file(file_path) do
    file_path
    |> File.stream!()
    |> Stream.map(&String.trim/1)
    |> Stream.filter(&(String.length(&1) > 0))
    |> Stream.map(&String.upcase/1)
    |> Enum.take(1000)  # Only process first 1000 non-empty lines
  end

  # Parallel processing with Flow
  def parallel_word_count(text) do
    text
    |> String.split()
    |> Flow.from_enumerable()
    |> Flow.partition()
    |> Flow.reduce(fn -> %{} end, fn word, acc ->
      Map.update(acc, word, 1, &(&1 + 1))
    end)
    |> Flow.emit(:state)
    |> Enum.reduce(%{}, fn map, acc ->
      Map.merge(acc, map, fn _k, v1, v2 -> v1 + v2 end)
    end)
  end
end

# Protocol for serialization
defprotocol Serializable do
  @doc "Convert data structure to string representation"
  def serialize(data)
end

defimpl Serializable, for: Map do
  def serialize(map) do
    map
    |> Enum.map(fn {k, v} -> "#{k}:#{v}" end)
    |> Enum.join(",")
  end
end

defimpl Serializable, for: List do
  def serialize(list) do
    list
    |> Enum.map(&to_string/1)
    |> Enum.join("|")
  end
end

# Macro for creating getter/setter functions
defmodule PropertyMacros do
  defmacro property(name) do
    quote do
      def unquote(:"get_#{name}")(struct) do
        Map.get(struct, unquote(name))
      end

      def unquote(:"set_#{name}")(struct, value) do
        Map.put(struct, unquote(name), value)
      end
    end
  end

  defmacro properties(names) do
    for name <- names do
      quote do
        property(unquote(name))
      end
    end
  end
end

defmodule Person do
  import PropertyMacros

  defstruct [:name, :age, :email]

  properties([:name, :age, :email])

  def new(name, age, email) do
    %__MODULE__{name: name, age: age, email: email}
  end
end

# Task supervision and async processing
defmodule AsyncProcessor do
  def process_urls(urls) do
    urls
    |> Enum.map(&Task.async(fn -> fetch_url(&1) end))
    |> Enum.map(&Task.await(&1, 10_000))
  end

  defp fetch_url(url) do
    # Simulate HTTP request
    :timer.sleep(Enum.random(100..1000))
    {:ok, "Response from #{url}"}
  end

  def parallel_map(enumerable, func, max_concurrency \\ System.schedulers_online()) do
    enumerable
    |> Task.async_stream(func, max_concurrency: max_concurrency)
    |> Enum.map(fn {:ok, result} -> result end)
  end
end''',
    ]

    return "\n\n# ===== NEW ELIXIR EXAMPLE =====\n\n".join(elixir_examples)


def main():
    """Create and upload functional and logic programming examples."""
    print("🔮 Creating functional and logic programming language examples...")

    s3 = get_s3_client()

    # Create examples for each language
    languages = [
        ("erlang", create_erlang_examples(), "Erlang (actor model/concurrent)"),
        ("prolog", create_prolog_examples(), "Prolog (logic programming)"),
        ("elixir", create_elixir_examples(), "Elixir (functional/BEAM)"),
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

    print(f"\n🎯 Total functional/logic languages added: {total_size:.2f} MB")
    print("🎉 Enhanced programming paradigm diversity complete!")


if __name__ == "__main__":
    main()
