Compile:

cc -O3 -std=c99 -o spm sparse_predictive_memory.c


Train + generate:

./spm -m 200000 -h 4 -train moby.txt -prompt "Call me " -gen 200


Train from stdin + REPL:

cat corpus.txt | ./spm -m 80000 -h 3 -train - -repl


What it is (in plain English):

A sparse associative memory with M “hard locations”.

Each location stores a tiny histogram over the next byte (0..255).

Your current context is hashed to H locations → we increment those histograms for the next byte (learn), and sum them to predict.

It’s fully online (one pass), no backprop, no GPU, and you can see it sharpen as it experiences more text.

Tweakables to explore:

-m (memory size): more = better recall, more RAM (M × 256 × 2 bytes).

-h (hash touches): more = less noise, more CPU per step.

-ctx (soft context cap): 0 = unbounded; moderate values keep it nimble.

-sample: stochastic generation vs. greedy argmax.

Fun experiments:

Feed it your own writing, code, or MIDI bytes (map to 0..255).

Compare predictions with -h 2 vs -h 6.

Try tiny memory (-m 20000) and watch it struggle—then scale up.

Use the REPL: type text; it prints its next-byte guess live.

If you want, next I can:

Add saving/loading memory snapshots.

Switch alphabet (e.g., UTF-8 codepoints or symbol IDs).

Add intrinsic curiosity (track surprise; log “interesting moments”).

Layer a variable-order mixer (blend several context hashes).

Tell me what you try first, and I’ll tune it with you.


// Sparse Predictive Memory (SPM)
// --------------------------------
// "Tiny and tight but mighty" demo of a sparse associative predictor you can
// grow on a home machine. Educational C99, single-file, no deps.
//
// Core idea:
// - Maintain a *sparse* memory made of M independent "hard locations".
// - Each location stores a tiny histogram over the next symbol (here: bytes 0..255).
// - A *context* (sequence seen so far) hashes to H different locations.
// - To *learn*, increment the histograms at those H locations for the next symbol.
// - To *predict*, read those H histograms and sum them; the argmax is the next byte.
//
// This is essentially a Count-Min–style associative memory for next-token prediction.
// It behaves like a (very) light-weight Kanerva/SDM without explicit high-D bit vectors:
// the multiple hash functions stand in for addressing nearby locations. It is
// simple, incremental, and supports arbitrarily long contexts via a rolling hash.
//
// Why this is fun:
// - Online learning (one pass). No backprop. No GPUs. Works on streams.
// - Tiny: a few MB to tens of MB depending on M.
// - Watch it "grow": as you feed text, predictions sharpen.
// - Tunable sparsity via H (number of touches per step) and M (memory size).
//
// Compile:   cc -O3 -std=c99 -o spm sparse_predictive_memory.c
// Examples:
//   # Train on a text file and interactively predict
//   ./spm -m 200000 -h 4 -train moby.txt -prompt "Call me " -gen 200
//
//   # Train on stdin, then open REPL
//   cat your_corpus.txt | ./spm -m 100000 -h 3 -train -repl
//
//   # Pure REPL (type a few chars, see predictions)
//   ./spm -repl
//
// Notes:
// - Memory usage ≈ M * 256 * 2 bytes (uint16 counters). For M=200k -> ~100 MB.
//   Use smaller M for tiny runs (e.g., 50k -> ~25 MB). Use -h 2..6.
// - All operations are O(H). Super fast.
// - Extend easily to larger alphabets (e.g., UTF-8 code points, MIDI events).
//
// License: Public domain / CC0. Do whatever you want. Have fun.