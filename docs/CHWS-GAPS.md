# What chws and cnnx lacked for cmbd

Found while moving `cmbd-local` onto chws and cnnx (rev `f0cfdbd`). Neither
crate was changed; each item says what was done here instead.

## 1. A pack whose files lie directly in the store root

cmbd's cache directory has always been the model directory itself:
`<cache>/tokenizer.json`, `<cache>/onnx/<stem>.onnx[_data]`, and applications
keep caches of that shape. A `Pack` lives in `<root>/<id>/`, so the same layout
is only reachable with the id `.`. `Pack::check_declaration` accepts it and
every path comes out right (`Store::dir` is `<root>/.`, `is_cached`, `locate`
and `verify` work), but `Store::fetch_from` calls
`create_dir_all("<root>/.")`, which fails with `No such file or directory` when
`<root>` does not exist yet.

* Worked around: `fetch` creates the cache directory itself before calling
  `Store::fetch`.
* Proposed: `Store::fetch_from` creates `self.root` first, and `Pack::id == ""`
  (or `"."`) is documented as "the files lie in the store root", with a test.
  No signature changes.

## 2. The least cosine over the rows of a batch

The canary embeds four texts in one padded batch so that a device compiles one
shape. `Expect::Recorded` compares the batch as one flattened tensor; the cosine
of the whole batch hides one wrong text among three right ones (0.98234 for q4
where the worst single text is 0.97792). cmbd's bar is on the worst text.

* Worked around: the batch is compared by the kit and a `Spec::relation` holds
  each row to the bar on its own (`canary::spec`).
* Proposed:
  `pub fn compare_rows(got: &Tensor, want: &Tensor, tol: Tolerance) -> Result<Agreement, String>`
  comparing along the first dimension, giving the least cosine and largest
  difference over the rows, and `Expect::RecordedRows(Tensor)` using it, so
  `check_specs` reports the worst row.

## 3. The ONNX Runtime environment name

cnnx names its process-wide environment `chws`; cmbd named it `cmbd`. It shows in
ONNX Runtime logs and profiles only. Not worked around, nothing depends on it.
If wanted: `Cnnx::with_environment_name(&'static str)` before the first open.

## 4. Not gaps

* `Session::run_owned` moves the id buffers into ONNX Runtime; speed after the
  port equals or beats the one before (see `fixtures/baseline/speed.*.txt`).
* The conformance kit's `agree_across_devices` and `run_suite` run unchanged on
  the real model (`crates/cmbd-conformance/tests/devices.rs`).
* `chws::choose` and `open_best` rank model files by format and precision.
  `LocalEmbedder::open` takes the `Variant` the application asked for and
  nothing else may replace it (the variant must be the same on every device of
  one index), so the port calls `chws::select` directly, as ctts and cstt do,
  and does not offer the other variants.
