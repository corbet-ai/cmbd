# What chws and cnnx lacked for cmbd

Found while moving `cmbd-local` onto chws and cnnx (rev `f0cfdbd`). All three
are closed by chws rev `3e5443b`; each item says what was done here before and
what replaced it. cmbd now pins rev `30d19ee`, which is that code plus a fix to
`Store::fetch_from`: fetchers of one file at the same time no longer share a
partial file.

## 1. (closed) A pack whose files lie directly in the store root

cmbd's cache directory has always been the model directory itself:
`<cache>/tokenizer.json`, `<cache>/onnx/<stem>.onnx[_data]`, and applications
keep caches of that shape. A `Pack` lives in `<root>/<id>/`, so the same layout
is only reachable with the id `.`. `Pack::check_declaration` accepts it and
every path comes out right (`Store::dir` is `<root>/.`, `is_cached`, `locate`
and `verify` work), but `Store::fetch_from` calls
`create_dir_all("<root>/.")`, which fails with `No such file or directory` when
`<root>` does not exist yet.

* Closed in `3e5443b`: `Store::fetch_from` creates the root and the id `.` is
  documented; the workaround is removed. Before: `fetch` created the cache directory itself before calling
  `Store::fetch`.
* Proposed: `Store::fetch_from` creates `self.root` first, and `Pack::id == ""`
  (or `"."`) is documented as "the files lie in the store root", with a test.
  No signature changes.

## 2. (closed) The least cosine over the rows of a batch

The canary embeds four texts in one padded batch so that a device compiles one
shape. `Expect::Recorded` compares the batch as one flattened tensor; the cosine
of the whole batch hides one wrong text among three right ones (0.98234 for q4
where the worst single text is 0.97792). cmbd's bar is on the worst text.

* Closed in `3e5443b`: `canary::spec` uses `Expect::RecordedRows`; the extra
  `Spec::relation` is removed. Before: a relation held each row to the bar.
* Proposed:
  `pub fn compare_rows(got: &Tensor, want: &Tensor, tol: Tolerance) -> Result<Agreement, String>`
  comparing along the first dimension, giving the least cosine and largest
  difference over the rows, and `Expect::RecordedRows(Tensor)` using it, so
  `check_specs` reports the worst row.

## 3. (closed) The ONNX Runtime environment name

cnnx names its process-wide environment `chws`; cmbd named it `cmbd`. It shows in
ONNX Runtime logs and profiles only. Closed in `3e5443b` as `cnnx::set_environment_name`; `LocalEmbedder::open`
calls it with `cmbd` before the first open.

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
