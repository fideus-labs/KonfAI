/* SPDX-License-Identifier: Apache-2.0 */
// The landing's dynamic pieces: the search over the site's index and the reveals.
// The hero canvas is design/volume-hero.js, mounted from index.html.
// No dependency. The index below is written by hand: a page or a tool added to the site is added to it.
(function () {
  "use strict";

  // ---- search: the site's pages, the documentation's, the tools and the apps, filtered as you type ----
  var INDEX = [{"k":"page","t":"KonfAI","d":"KonfAI: a declarative medical-imaging execution engine, its published apps, its MCP server, Scout and Studio.","u":"index.html"},{"k":"page","t":"KonfAI Apps","d":"Published KonfAI applications: segmentation, synthesis and registration systems packaged with one contract.","u":"apps.html"},{"k":"page","t":"KonfAI Scout","d":"An agent that inspects a segmentation, registration or synthesis result and reports localised defects with evidence.","u":"scout.html"},{"k":"page","t":"KonfAI Studio","d":"A chat web UI over the KonfAI MCP server: inspect, train, predict, evaluate, compare and view from one conversation.","u":"studio.html"},{"k":"docs","t":"The big picture","d":"The map: the life of a method, the engine in four ideas, what is built on it.","u":"https://konfai.readthedocs.io/en/latest/overview.html"},{"k":"docs","t":"Installation","d":"Install KonfAI, its image readers and its extras.","u":"https://konfai.readthedocs.io/en/latest/getting-started/installation.html"},{"k":"docs","t":"Quickstart","d":"Train, predict and evaluate a first segmentation on one CPU.","u":"https://konfai.readthedocs.io/en/latest/quickstart.html"},{"k":"docs","t":"Configuration","d":"One YAML per workflow: roots, dataset, groups, transforms, patches, models.","u":"https://konfai.readthedocs.io/en/latest/config_guide/index.html"},{"k":"docs","t":"CLI reference","d":"TRAIN, RESUME, PREDICTION, EVALUATION, TRANSFORM and every option.","u":"https://konfai.readthedocs.io/en/latest/reference/cli.html"},{"k":"docs","t":"Storage formats","d":"The layout KonfAI reads and the formats it reads by region.","u":"https://konfai.readthedocs.io/en/latest/reference/components/storage-backends.html"},{"k":"docs","t":"Prepare a dataset","d":"Resample, convert or combine a cohort with TRANSFORM.","u":"https://konfai.readthedocs.io/en/latest/usage/making-data.html"},{"k":"docs","t":"Working out of core","d":"Images larger than memory: what streams and what to tune.","u":"https://konfai.readthedocs.io/en/latest/usage/large-images.html"},{"k":"docs","t":"Run a published app","d":"Published bundles, Hugging Face, the one-line CLI, 3D Slicer.","u":"https://konfai.readthedocs.io/en/latest/usage/apps.html"},{"k":"docs","t":"Register two images","d":"IMPACT-Reg presets for a fixed and a moving image.","u":"https://konfai.readthedocs.io/en/latest/usage/registration.html"},{"k":"docs","t":"MCP server","d":"Connect an MCP client and let an agent drive KonfAI.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html"},{"k":"docs","t":"Use KonfAI Studio","d":"A chat in your browser that runs your experiments.","u":"https://konfai.readthedocs.io/en/latest/usage/studio.html"},{"k":"docs","t":"Inspect a result with Scout","d":"A visual inspector of results: install it, read its report.","u":"https://konfai.readthedocs.io/en/latest/usage/scout.html"},{"k":"page","t":"FidLab","d":"FidLab: an agent that improves a medical-imaging method, judged by FidOpt. Under construction.","u":"fidlab.html"},{"k":"page","t":"KonfAI Edge","d":"KonfAI apps in a browser tab, no server. Under construction.","u":"edge.html"},{"k":"page","t":"FidOpt","d":"The benchmark: registration, segmentation and synthesis methods scored on public datasets by the same rules.","u":"https://fidopt.io/"},{"k":"tool","t":"describe_konfai_capabilities","d":"What KonfAI can do and which tool to reach for: the four workflows, the component kinds, the extension model, which actions are safe and which destroy data.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"list_components","d":"Built-in KonfAI components of one kind (model, loss, metric, transform, augmentation, scheduler, ...): name, where it goes in the YAML, the classpath to inspect.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"inspect_object_signature","d":"Signature, defaults, doc and contract hints of any configurable classpath: built-in, local File:Class, external package.module:Class, or a declarative .yml model (its hyperparameters, loss-attachable leaves and how to adapt it, with the file's content: no read_file needed).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"describe_config_schema","d":"Top-level schema of a workflow config (train, prediction, evaluation, transform), generated from KonfAI's own classes: each field's literal yaml_key, type, default, whether required, and the classpath to drill into with inspect_object_signature.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"describe_extension_points","d":"How to add a component of a kind (loss, metric, model, transform, augmentation, scheduler, pretrained model): the base class, the required methods, the YAML reference syntaxes (builtin, File:Class, package.module:Class) and the gotcha.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"check_component","d":"Pre-flight a component before wiring it into a config.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"inspect_dataset","d":"Groups, entry hints, ambiguities and sampled statistics (shapes channel-first) of one dataset root (include_stats=False for a fast structure scan, groups=[one] for focused statistics).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"read_file","d":"Read a bounded text range of one file.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"preview_volume","d":"One slice of a volume as a PNG (any SimpleITK-readable file), windowed between the 1st and 99th percentile and downsampled, for a visual check of a case or a prediction; the plane's min, max, mean and unique values come with it (a black image is a constant plane).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"prepare_dataset_aliases","d":"Copy, symlink or move dataset files under new group names when the content is right but the filenames do not match the intended config.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"design_config_strategy","d":"A config-writing plan from the task, the dataset root(s), the group roles and the modeling intent: dataset summary, config plan, customisation options, unresolved questions, compatible example templates.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"initialize_session","d":"Create or reset the current session workspace, optionally seeded from an example template (read_file('templates://list') lists them; include_support_files=True copies its local .py).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"write_workflow_config","d":"Write one workflow YAML (train, prediction, evaluation, transform) into the session and check it against KonfAI's schema: schema_errors lists every mistake with the nearest valid key; the file is written either way.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"write_session_file","d":"Write one support file into the current session (Model.py, Loss.py, a transform, a manifest).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"check_config","d":"Check the session's workflow config.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"summarize_session","d":"One compact snapshot of the current session: readiness, jobs, metric summaries, and on request the leaderboard, a log tail and a config validation.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"leaderboard","d":"Ranked metrics across the session's completed runs, one metric and split, direction-aware, with the available metrics and splits.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"get_run_metrics","d":"Full evaluation metrics (per-case values and aggregates) of one run or app trial, from Evaluations/<run>/Metric_<split>.json.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"compare_runs","d":"Two runs metric by metric on aligned cases: means, per-case deltas, a direction-aware winner (loss-like metrics count lower as better).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"diff_run_configs","d":"Unified diff of the exact configs two jobs ran with, from their immutable launch-time snapshots.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"describe_model_outputs","d":"The addressable module paths of the session config's networks: the exact keys outputs_criterions and outputs_dataset accept (terminal=true marks output heads).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"read_training_curves","d":"A run's training curves (scalars over iterations) from its TensorBoard event files, downsampled to max_points.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_train","d":"Launch a training job from the session Config.yml (after check_config).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_resume","d":"Resume a training from a checkpoint (model, optimizer, scheduler and counters restored), or warm-start a fine-tune with weights_only=True (weights only; prefer fine_tune_app for an app used as published).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_prediction","d":"Launch a prediction job from the session Prediction.yml with a checkpoint of the session (models picks which).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_evaluation","d":"Launch an evaluation job from the session Evaluation.yml on existing predictions.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_transform","d":"Batch-process a dataset with the session Transform.yml chain: read, transform, write.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_batch","d":"Run several training configs sequentially server-side (a sweep, fold training), blocking until the batch ends, with per-run outcomes.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"generate_folds","d":"Split a dataset into K cross-validation folds: one case-list file per fold in the session, plus the subset stanzas to paste into each config ('folds/fold_0.txt' keeps those cases, '~file' the others).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"get_job_status","d":"The state of one job (job_id) or of every job of the session (no job_id).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"cancel_job","d":"Stop a running job: requests cancellation and waits briefly for a clean shutdown.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"control_training","d":"Steer a RUNNING training without restarting it: lr and it_validation are applied at its next poll boundary and recorded in the run's config snapshot; validate_now=True runs a validation pass at the next iteration.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"read_live_metrics","d":"Parsed runtime metrics of a running or finished training (latest snapshot, recent entries, per-stage summaries) instead of raw log lines.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"read_job_log","d":"A job's console or runtime log: the last max_lines, or the lines matching a regex, to find the traceback.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"list_apps","d":"Published KonfAI apps from the catalogue (shipped, workspace file, KONFAI_MCP_APP_CATALOG), HuggingFace repos expanded.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"describe_app","d":"One app's manifest: description, input and output modalities, inference, evaluation and uncertainty capabilities, checkpoints, terminology.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_app","d":"Run a published app as published on the user's data: action infer, evaluate (the app's own Evaluation.yml against gt), uncertainty, or pipeline (all three).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"fine_tune_app","d":"Fine-tune a published app's checkpoint on the user's dataset without authoring a config (epochs, it_validation, lr, batch_size as parameters; set_parameters for the model's tunables), as a tracked job that writes a runnable app bundle to output.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"fetch_app","d":"Bring a published app into the session.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"package_app_from_session","d":"Package a model trained in this session into a runnable app bundle (app.json, config, checkpoint, optional Model.py, requirements, support_files, ONNX export) that describe_app and run_app consume.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"app_sources","d":"Edit the workspace app catalogue that list_apps merges: action 'add' persists an app path or HuggingFace repo across sessions, 'remove' drops it.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_registration_evaluate","d":"Score a registration against what the pair has: labels (Dice), landmarks (TRE in mm, fixed points pushed through the transform), same-modality images (MAE), and a field's folded-voxel fraction.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_scout_inspection","d":"Have KonfAI Scout inspect one result visually (segmentation, registration or synthesis): a vision model looks at slices, zooms and overlays, measures regions with KonfAI Eval and reports localised defects with evidence, as a tracked job under Scout/<name>.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"read_scout_report","d":"A finished Scout inspection by name: verdict, observations (kind, defect, severity, confidence, box in mm, cited views and measurements), measurements, views, usage, budget; no image bytes.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"fidopt_catalog","d":"FidOpt's benchmark catalogue through its own code: one line per dataset (task, anatomy, modalities, cases; task= and anatomy= narrow it) and the methods of the task; with dataset=<name>, that dataset's descriptor (cases, truth, labels, licence) and the methods of its task.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"fidopt_table","d":"A FidOpt dataset's board (fidopt table --json): one line per method and machine, published scores and local rows.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"fidopt_run","d":"Launch one FidOpt operation as a tracked job: check, run or tune a method on a dataset's cases (only the operations KONFAI_MCP_FIDOPT_ALLOWED permits); scout='PROVIDER[:MODEL]' adds Scout's inspection of the scored outputs.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"session","d":"Manage session workspaces: action 'list' (says whether a host pinned the session); 'create' (name; switches to it; from_example seeds it in the same call, else the workspace is empty until initialize_session); 'switch' (name); 'delete' (the current one; force cancels its jobs); 'import' (adopt an on-disk KonfAI experiment from source_dir: its configs and code, its artifacts linked, copied or left out).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"export_run_record","d":"The reproducibility record of one run in one payload: the job manifest (command, devices, environment with package versions), the launch-time config snapshots, the resolved config, every split's metrics and a log tail.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"delete_run","d":"Delete one run's outputs of a kind (train: its Statistics and Checkpoints; prediction, evaluation, uncertainty: its folder; transform: its plan and log only), jailed to the session.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"}];
  var input = document.getElementById("q"), box = document.getElementById("results");
  if (input && box) {
    // a combobox over the listbox: the input keeps focus, aria-activedescendant names the option the arrows select
    input.setAttribute("role", "combobox"); input.setAttribute("aria-autocomplete", "list");
    var sel = -1, hits = [];
    function open(on) { box.classList.toggle("on", on); input.setAttribute("aria-expanded", on ? "true" : "false"); }
    function render(q) {
      q = q.trim().toLowerCase();
      box.innerHTML = ""; sel = -1; hits = []; mark();
      if (!q) { open(false); return; }
      hits = INDEX.filter(function (e) { return (e.t + " " + e.d).toLowerCase().indexOf(q) >= 0; }).slice(0, 8);
      if (!hits.length) { box.innerHTML = '<div class="none">Nothing matches.</div>'; open(true); return; }
      hits.forEach(function (e, i) {
        var a = document.createElement("a"); a.href = e.u; a.setAttribute("role", "option"); a.id = "hit-" + i;
        var k = document.createElement("span"); k.className = "k"; k.textContent = e.k;
        var t = document.createElement("span"); t.className = "t"; t.textContent = e.t;
        var d = document.createElement("span"); d.className = "d"; d.textContent = e.d;
        t.appendChild(d); a.appendChild(k); a.appendChild(t); box.appendChild(a);
      });
      open(true);
    }
    function mark() {
      for (var i = 0; i < box.children.length; i++) box.children[i].setAttribute("aria-selected", i === sel ? "true" : "false");
      if (sel >= 0) input.setAttribute("aria-activedescendant", "hit-" + sel); else input.removeAttribute("aria-activedescendant");
    }
    input.addEventListener("input", function () { render(input.value); });
    input.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape") { open(false); input.blur(); }
      else if (ev.key === "ArrowDown" && hits.length) { ev.preventDefault(); sel = (sel + 1) % hits.length; mark(); }
      else if (ev.key === "ArrowUp" && hits.length) { ev.preventDefault(); sel = (sel - 1 + hits.length) % hits.length; mark(); }
      else if (ev.key === "Enter" && hits.length) { location.href = hits[Math.max(sel, 0)].u; }
    });
    document.addEventListener("click", function (ev) { if (!box.contains(ev.target) && ev.target !== input) open(false); });
    input.addEventListener("focus", function () { // the apps, as Hugging Face lists them, after the pages
      hub().then(function (models) { return Promise.all(models.filter(ours).map(appsOf)); }).then(function (lists) {
        INDEX.splice.apply(INDEX, [INDEX.findIndex(function (e) { return e.k !== "page"; }), 0].concat([].concat.apply([], lists).map(function (app) { return { k: "app", t: app.title + " · " + app.name, d: about(app), u: "apps.html?app=" + encodeURIComponent(app.ref) }; })));
        if (input.value) render(input.value);
      }).catch(function () {});
    }, { once: true });
  }

  // ---- motion: a block rises as it scrolls into view (components.css .k-reveal); a figure counts up once ----
  var still = matchMedia("(prefers-reduced-motion: reduce)").matches, blocks = document.querySelectorAll(".k-reveal");
  function count(el) {
    var raw = el.getAttribute("data-count"), end = parseFloat(raw), digits = (raw.split(".")[1] || "").length, t0 = performance.now();
    (function tick(now) {
      var k = Math.min(1, (now - t0) / 900), e = 1 - Math.pow(1 - k, 3);
      el.textContent = (end * e).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
      if (k < 1) requestAnimationFrame(tick);
    })(t0);
  }
  if (still) { blocks.forEach(function (b) { b.classList.add("in"); }); }
  else {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        var el = e.target, i = el.parentNode ? Array.prototype.indexOf.call(el.parentNode.children, el) : 0;
        el.style.transitionDelay = (i % 3) * 60 + "ms"; el.classList.add("in"); io.unobserve(el);
        el.querySelectorAll("[data-count]").forEach(count);
      });
    }, { rootMargin: "0px 0px -8% 0px" });
    blocks.forEach(function (b) { io.observe(b); });
  }

  // ---- the loop: a pulse walks the stages, goes back once from the score to the engine through FidLab, then on to ship ----
  var map = document.getElementById("loopmap");
  if (map) {
    var stages = map.querySelectorAll(".stage"), back = map.querySelector(".back"),
      pulse = map.querySelector(".pulse"), trail = map.querySelector(".trail");
    var LAB = 5, SEQ = [0, 1, 2, 3, 4, LAB, 1, 2, 3, 4, 6], at = 0, last = 0, timer = 0, seen = false;
    var centre = function (k) {
      var n = stages[k].querySelector(".node").getBoundingClientRect(), m = map.getBoundingClientRect();
      return [n.left + n.width / 2 - m.left, n.top + n.height / 2 - m.top];
    };
    var show = function (k) { // the pulse on stage k, the trail from the first stage to it, along the rail's axis
      var p = centre(k), o = centre(0), e = centre(stages.length - 1);
      var down = Math.abs(e[1] - o[1]) > Math.abs(e[0] - o[0]); // the rail's axis: a node that leaves "on" reads a few pixels off
      last = k;
      pulse.style.transform = "translate(" + p[0] + "px," + p[1] + "px)";
      pulse.style.setProperty("--pulse", getComputedStyle(stages[k]).getPropertyValue("--k-hue"));
      trail.style.left = o[0] - (down ? 1 : 0) + "px"; trail.style.top = o[1] - (down ? 0 : 1) + "px";
      // The trail spans the rail once and is scaled to the stage: a length that animates would lay the page out again.
      trail.style.width = down ? "2px" : e[0] - o[0] + "px"; trail.style.height = down ? e[1] - o[1] + "px" : "2px";
      trail.style.transform = down ? "scaleY(" + (p[1] - o[1]) / (e[1] - o[1]) + ")" : "scaleX(" + (p[0] - o[0]) / (e[0] - o[0]) + ")";
    };
    var step = function () {
      var k = SEQ[at];
      if (at === 0) stages.forEach(function (x) { x.classList.remove("seen"); });
      stages.forEach(function (x) { x.classList.remove("on"); });
      back.classList.toggle("on", k === LAB || SEQ[at - 1] === LAB);
      stages[k].classList.add("on", "seen"); show(k); pulse.classList.add("on");
      at = (at + 1) % SEQ.length;
    };
    var run = function () { clearInterval(timer); timer = 0; if (seen && !document.hidden) { step(); timer = setInterval(step, 1700); } };
    if (still) stages.forEach(function (x) { x.classList.add("seen"); });
    else {
      new IntersectionObserver(function (e) { seen = e[0].isIntersecting; run(); }, { threshold: 0.25 }).observe(map);
      document.addEventListener("visibilitychange", run);
      addEventListener("resize", function () { if (timer) show(last); });
    }
  }

  // ---- the config types itself: a line starts when those before it are typed, the line KonfAI writes back last ----
  var yaml = document.querySelector(".yaml");
  if (yaml && !still) {
    var lines = Array.prototype.slice.call(yaml.querySelectorAll("span")), typed = 0, label;
    lines.filter(function (l) { return !l.matches(".wb"); }).concat(lines.filter(function (l) { return l.matches(".wb"); })).forEach(function (line) {
      if (line.matches(".wb")) typed += 20; // a pause: KonfAI writes once the file is read
      [line, label = line.nextElementSibling].forEach(function (el) { el.style.setProperty("--n", line.textContent.length); el.style.setProperty("--at", typed); });
      typed += line.textContent.length;
    });
    // The lines' animations play once: removing the class and reading the layout lets them start over.
    var write = function () { yaml.classList.remove("run"); void yaml.offsetWidth; yaml.classList.add("run"); yaml.classList.remove("out"); };
    yaml.classList.add("out");
    yaml.addEventListener("animationend", function (e) {
      if (e.target === label && e.pseudoElement === "") setTimeout(function () { yaml.classList.add("out"); setTimeout(write, 400); }, 3500);
    });
    new IntersectionObserver(function (e, seen) { if (e[0].isIntersecting) { seen.disconnect(); write(); } }, { threshold: 0.5 }).observe(yaml);
  }

  // ---- the doors into the applications ----
  // KonfAI Edge has no public address until its release: EDGE stays empty, and edge.html shows the choices without the run.
  var EDGE = "", edge = "";
  (function () {
    // A preview on this machine names an address with ?edge=, kept for the visit. Only a loopback one is taken:
    // the page would otherwise run whatever a link to this site names.
    var asked = new URLSearchParams(location.search).get("edge");
    try { if (asked) sessionStorage.setItem("konfai-edge", asked); asked = sessionStorage.getItem("konfai-edge"); } catch (e) {}
    edge = asked && /^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?(\/|$)/.test(asked) ? asked : EDGE;
    if (edge) document.querySelectorAll("[data-edge]").forEach(function (door) {
      door.classList.add("live");
      var tag = door.querySelector(".tag"), go = door.querySelector("[data-live]");
      if (tag) tag.remove();
      if (go) go.textContent = go.getAttribute("data-live");
    });
    // A Studio is the visitor's own, on their machine, at an address only they set (the Studio page's field).
    var HOME = "http://127.0.0.1:8730", none = document.getElementById("studio-none"), field = document.getElementById("studio-at");
    var studio = function () { try { return localStorage.getItem("konfai-studio") || HOME; } catch (e) { return HOME; } };
    if (field) {
      field.value = studio();
      field.addEventListener("change", function () {
        try { var u = new URL(field.value); if (/^https?:$/.test(u.protocol)) localStorage.setItem("konfai-studio", u.origin); } catch (e) {}
        field.value = studio();
      });
    }
    // A door asks whether the Studio answers before going there. If it does not, the page says so where it can,
    // or the door leads where its link does: the page that says how to get it.
    document.addEventListener("click", function (e) {
      var door = e.target.closest("[data-studio]");
      if (!door || e.button || e.metaKey || e.ctrlKey || e.shiftKey) return;
      e.preventDefault();
      var at = studio();
      fetch(at + "/", { mode: "no-cors", signal: AbortSignal.timeout(2500) }).then(
        function () { location.href = at + "/" + door.getAttribute("data-studio"); },
        function () { if (!none) { location.href = door.href; return; } none.querySelector("a").href = at + "/" + door.getAttribute("data-studio"); none.hidden = false; });
    });
  })();

  // ---- out of core: twelve real reads of a 1.98 GiB volume. Storage keeps it, memory holds one window, results go back ----
  var ooc = document.getElementById("ooc");
  if (ooc && ooc.getContext) (function () { // its own scope: its names are short, and the search above owns `box`
    var g = ooc.getContext("2d"), css = getComputedStyle(ooc), ready = 0;
    var HUE = css.getPropertyValue("--k-hue").trim(), INK = css.getPropertyValue("--k-hue-ink").trim(), MUTED = css.getPropertyValue("--muted").trim();
    // the plane is 1775 x 1331 voxels in chunks of 256; the windows are 512 wide and overlap, as the engine's patches do
    var PW = 1775, PH = 1331, P = 512, C = 256, XS = [0, 421, 842, 1263], YS = [0, 410, 819], N = 12, TILE = 320, TICK = 950, REST = 3;
    var box = function (x, y, w, h) { g.beginPath(); g.roundRect(x, y, w, h, 6); };
    var draw = function (t) {
      var dpr = devicePixelRatio || 1, W = ooc.clientWidth, H = ooc.clientHeight;
      if (ooc.width !== Math.round(W * dpr) || ooc.height !== Math.round(H * dpr)) { ooc.width = Math.round(W * dpr); ooc.height = Math.round(H * dpr); }
      g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
      if (ready < 2) return;
      // three panels when there is room (storage, memory, the output), two on a phone
      var wide = W > 460, gap = wide ? 34 : 14, top = 20, u = Math.min(H - top, (W - gap * (wide ? 2 : 1)) / (wide ? 11 / 3 : 7 / 3)), ow = u * 4 / 3;
      var x0 = (W - (wide ? 2 * ow + u + 2 * gap : ow + u + gap)) / 2, mx = x0 + ow + gap, rx = mx + u + gap, y0 = top + (H - top - u) / 2;
      var k = Math.floor(t / TICK) % (N + REST), f = (t % TICK) / TICK, on = k < N, at = Math.min(k, N - 1), fade = k === N + REST - 1 ? 1 - f : 1;
      var win = function (i) { return [XS[i % 4] / PW * ow, YS[i >> 2] / PH * u, P / PW * ow, P / PH * u]; };
      var from = win(Math.max(0, at - 1)), to = win(at), m = on ? ease(f / 0.4) : 1, wx = from[0] + (to[0] - from[0]) * m, wy = from[1] + (to[1] - from[1]) * m, ww = to[2], wh = to[3];
      var grid = function (x) { // the chunks of the store
        g.globalAlpha = 0.14; g.strokeStyle = INK; g.lineWidth = 1; g.beginPath();
        for (var c = C; c < PW; c += C) { g.moveTo(x + c / PW * ow, y0); g.lineTo(x + c / PW * ow, y0 + u); }
        for (c = C; c < PH; c += C) { g.moveTo(x, y0 + c / PH * u); g.lineTo(x + ow, y0 + c / PH * u); }
        g.stroke();
      };
      g.font = css.font; g.textBaseline = "top"; g.globalAlpha = 1;
      g.fillStyle = MUTED; g.fillText("STORAGE \u00b7 1.98 GIB", x0, 1);
      g.fillStyle = INK; g.fillText("MEMORY \u00b7 0.50 MIB", mx, 1);
      // storage: the whole plane stays dim; the chunks under the window are read, and only the window is lit
      g.save(); box(x0, y0, ow, u); g.clip();
      g.globalAlpha = 0.34; g.drawImage(over, x0, y0, ow, u); grid(x0);
      if (on) {
        g.globalAlpha = 0.2; g.fillStyle = HUE;
        var cx0 = Math.floor(wx / ow * PW / C), cy0 = Math.floor(wy / u * PH / C), cx1 = Math.floor((wx + ww - 0.01) / ow * PW / C), cy1 = Math.floor((wy + wh - 0.01) / u * PH / C);
        g.fillRect(x0 + cx0 * C / PW * ow, y0 + cy0 * C / PH * u, (cx1 - cx0 + 1) * C / PW * ow, (cy1 - cy0 + 1) * C / PH * u);
        g.save(); g.beginPath(); g.rect(x0 + wx, y0 + wy, ww, wh); g.clip(); g.globalAlpha = 1; g.drawImage(over, x0, y0, ow, u); g.restore();
      }
      g.restore();
      // memory: that one window at full resolution, and nothing once the sweep is over
      var held = on ? 1 : k === N ? 1 - ease(f / 0.5) : 0, shown = on ? ease((f - 0.22) / 0.3) : 1;
      g.globalAlpha = 0.07; g.fillStyle = HUE; box(mx, y0, u, u); g.fill();
      g.save(); box(mx, y0, u, u); g.clip();
      var patch = function (i, alpha) { g.globalAlpha = alpha; g.drawImage(tiles, (i % 4) * TILE, (i >> 2) * TILE, TILE, TILE, mx, y0, u, u); };
      if (at && shown < 1) patch(at - 1, held);
      patch(at, held * (at ? shown : 1));
      g.restore();
      g.globalAlpha = 1; g.strokeStyle = INK; g.lineWidth = 1.5;
      if (on) {
        g.strokeRect(x0 + wx, y0 + wy, ww, wh); box(mx, y0, u, u); g.stroke();
        g.globalAlpha = 0.6; g.setLineDash([3, 5]); g.lineDashOffset = -t / 30;
        g.beginPath(); g.moveTo(x0 + wx + ww, y0 + wy + wh / 2); g.lineTo(mx - 5, y0 + u / 2); g.stroke();
      }
      if (wide) { // the output store: each window written in its place, the overlaps blended
        var done = on ? k : N, writing = on ? ease((f - 0.55) / 0.3) : 0;
        if (writing) { g.beginPath(); g.moveTo(mx + u + 5, y0 + u / 2); g.lineTo(rx + to[0], y0 + to[1] + wh / 2); g.stroke(); }
        g.setLineDash([]); g.globalAlpha = 1; g.fillStyle = MUTED; g.fillText("WRITTEN BACK \u00b7 " + (done + (writing > 0.5 ? 1 : 0)) + "/" + N, rx, 1);
        g.save(); box(rx, y0, ow, u); g.clip();
        g.globalAlpha = 0.05; g.fillStyle = HUE; g.fillRect(rx, y0, ow, u); grid(rx);
        for (var s = 0; s <= done && s < N; s++) {
          var w = win(s); g.globalAlpha = 0.3 * fade * (s === done ? writing : 1); g.fillStyle = HUE; g.fillRect(rx + w[0], y0 + w[1], w[2], w[3]);
        }
        g.restore();
        if (writing) { g.globalAlpha = writing; g.strokeRect(rx + to[0], y0 + to[1], ww, wh); }
      }
      g.setLineDash([]);
    };
    var over = new Image(), tiles = new Image(), raf = 0, frame = function (now) { draw(now); raf = requestAnimationFrame(frame); }, one = function () { draw(TICK * 6.8); };
    over.onload = tiles.onload = function () { ready++; if (still) one(); };
    over.src = "assets/ooc-overview.webp"; tiles.src = "assets/ooc-patches.webp";
    if (still) addEventListener("resize", one);
    else new IntersectionObserver(function (e) { cancelAnimationFrame(raf); if (e[0].isIntersecting) raf = requestAnimationFrame(frame); }).observe(ooc);
  })();

  // ---- IMPACT: a slider laid over its picture sets the layer read, or where the MR sits; each is shown at work once, then left to the visitor ----
  function ease(f) { f = Math.max(0, Math.min(1, f)); return f * f * (3 - 2 * f); }
  function play(range, path, ms) { // walks a slider along a path while it is in view; the first touch ends the walk
    var k = 0, timer = 0, end = function () { clearInterval(timer); k = path.length; };
    if (still) return;
    range.addEventListener("pointerdown", end); range.addEventListener("keydown", end);
    new IntersectionObserver(function (seen) {
      clearInterval(timer);
      if (seen[0].isIntersecting && k < path.length) timer = setInterval(function () {
        range.value = path[k++]; range.dispatchEvent(new Event("input"));
        if (k >= path.length) clearInterval(timer);
      }, ms);
    }, { threshold: 0.6 }).observe(range);
  }
  document.querySelectorAll(".walk input").forEach(function (range) {
    var card = range.closest("article"), says = card.querySelector(".says");
    var set = function () {
      card.style.setProperty("--i", range.value);
      says.textContent = range.dataset.says.split("|")[range.value];
      range.setAttribute("aria-valuetext", says.textContent);
    };
    range.addEventListener("input", set); set();
    play(range, [0, 1, 2, 3, 4, 5, 6, 7], 1100);
  });
  document.querySelectorAll(".valley input").forEach(function (range) {
    var card = range.closest("article"), lines = card.querySelectorAll("polyline"), dots = card.querySelectorAll(".valley i"), keys = card.querySelectorAll(".keys b"), off = card.querySelector("[role=img] span");
    var sweep = [], v = +range.value, d = 2;
    var set = function () {
      var mm = +range.value, read = [];
      card.style.setProperty("--mm", mm);
      off.textContent = (mm > 0 ? "+" : mm < 0 ? "−" : "") + Math.abs(mm) + " mm";
      lines.forEach(function (line, n) { // a curve is drawn in percent of the plot: twice its value in place at the top, 0.85 of it at the bottom
        var y = line.points.getItem((mm + 20) / 2).y;
        dots[n].style.setProperty("--y", y);
        keys[n].textContent = "×" + (2 - y * 0.0115).toFixed(2);
        read.push(keys[n].parentNode.textContent);
      });
      range.setAttribute("aria-valuetext", off.textContent + ": " + read.join(", "));
    };
    range.addEventListener("input", set); set();
    do { v += d; if (Math.abs(v) === 16) d = -d; sweep.push(v); } while (v !== +range.value || d < 0); // out to 16 mm, across to -16, and back
    play(range, sweep, 240);
  });

  // ---- IMPACT, the scan: a chip names it. A scan is its sheets, which the stylesheet holds, and the numbers measured on it, which its chip holds ----
  var cases = document.querySelector(".case"), place = document.querySelector("main");
  if (cases) (function () {
    var walk = document.querySelector(".walk input"), valley = document.querySelector(".valley"), curves = valley.querySelectorAll("polyline");
    var first = cases.querySelector("button"); // the scan the page is written with: its numbers are read off the page
    first.dataset.says = walk.dataset.says; first.dataset.curves = [].map.call(curves, function (c) { return c.getAttribute("points"); }).join(";");
    cases.addEventListener("click", function (e) {
      var chip = e.target.closest("button");
      if (!chip || chip.getAttribute("aria-pressed") === "true") return;
      cases.querySelectorAll("button").forEach(function (other) { other.setAttribute("aria-pressed", other === chip); });
      place.dataset.case = chip.dataset.case;
      walk.dataset.says = chip.dataset.says;
      chip.dataset.curves.split(";").forEach(function (points, n) { curves[n].setAttribute("points", points); });
      valley.querySelector("polygon").setAttribute("points", curves[0].getAttribute("points") + " 100,100 0,100");
      walk.dispatchEvent(new Event("input")); valley.querySelector("input").dispatchEvent(new Event("input"));
      place.dispatchEvent(new Event("scan"));
    });
  })();

  // ---- IMPACT, the sampled route: a descent along one axis that reads 64 places drawn anew at each iteration, run here on the measured distances ----
  var routes = document.querySelector(".routes .sampled");
  if (routes) (function () {
    var N = 64, R = 64, W = R * 21, LAST = 60, sheet = new Image(), px, cells, mm, k, trace, even, timer = 0, watch, top, fall, gain;
    var g = routes.querySelector("canvas").getContext("2d"), pair = new Image(), css = getComputedStyle(routes), lines = routes.querySelectorAll("polyline"), under = routes.querySelector("polygon"), says = routes.querySelectorAll("b");
    var distance = function (at) { // what a place reads with the MR `at` millimetres off, between the two maps measured around it
      var u = (Math.min(20, Math.max(-20, at)) + 20) / 2, i = Math.min(19, Math.floor(u)), t = u - i;
      return function (c) { return ((1 - t) * px[c + 4 * R * i] + t * px[c + 4 * R * (i + 1)] - 1) / 127; }; // a grey of the sheet is 1 + 127 times a distance
    };
    var loss = function (at, drawn) { return drawn.map(distance(at)).reduce(function (a, b) { return a + b; }) / N; }; // the mean over the places drawn
    var again = function () { mm = 20; k = 0; trace = [[], []]; };
    var square = function (c) { var x = c / 4 % W, y = Math.floor(c / 4 / W); return [x * 5, y * 5, (x - x % 3) * 10 + 3.5, (y - y % 3) * 10 + 3.5]; }; // a place on the pair's sheet, and its square in the canvas, on a grid
    var plotted = function (v) { return k + "," + ((top - v) / fall * 100).toFixed(1); }; // the plot runs from the loss `top` down by `fall`
    var step = function () {
      var drawn = [], here, slope, read = distance(mm), off = Math.round(mm / css.getPropertyValue("--span") * 320); // how far the MR is, in pixels of the sheet
      while (drawn.length < N) drawn.push(cells[Math.floor(Math.random() * cells.length)]);
      here = loss(mm, drawn); slope = (loss(mm + 2, drawn) - loss(mm - 2, drawn)) / 4;
      g.clearRect(0, 0, 640, 640); g.shadowColor = css.getPropertyValue("--k-hue"); g.shadowBlur = 26;
      drawn.forEach(function (c) { var p = square(c), v = read(c); g.globalAlpha = Math.min(1, 0.3 + 1.8 * v * v); g.fillRect(p[2], p[3], 23, 23); g.fillRect(p[2], p[3], 23, 23); }); // a halo as bright as the distance read there
      g.globalAlpha = 1; g.shadowBlur = 0; g.lineWidth = 2; g.strokeStyle = css.getPropertyValue("--k-hue-ink");
      drawn.forEach(function (c) { // a place is nine pixels of the pair, enlarged: the CT, and over it the MR where it now sits
        var p = square(c), i, sx, sy, mr;
        for (i = 0; i < 9; i++) {
          sx = p[0] + 2 * (i % 3); sy = p[1] + 2 * Math.floor(i / 3); mr = 320 + sx - off;
          g.drawImage(pair, sx, sy, 1, 1, p[2] + 8 * (i % 3), p[3] + 8 * Math.floor(i / 3), 7, 7);
          g.globalCompositeOperation = "screen"; if (mr >= 320 && mr < 640) g.drawImage(pair, mr, sy, 1, 1, p[2] + 8 * (i % 3), p[3] + 8 * Math.floor(i / 3), 7, 7);
          g.globalCompositeOperation = "source-over";
        }
        g.strokeRect(p[2] - 2, p[3] - 2, 27, 27);
      });
      even = k ? even + (here - even) / 4 : here;
      trace[0].push(plotted(here)); trace[1].push(plotted(even));
      lines.forEach(function (line, n) { line.setAttribute("points", trace[n].join(" ")); });
      under.setAttribute("points", trace[1].join(" ") + " " + k + ",100 0,100");
      says[0].textContent = k; says[1].textContent = here.toFixed(3);
      routes.style.setProperty("--mm", mm.toFixed(2));
      mm -= Math.max(-1.5, Math.min(1.5, gain * slope)); k++;
    };
    sheet.onload = function () {
      var canvas = document.createElement("canvas"), g = canvas.getContext("2d"), c;
      canvas.width = W; canvas.height = R; g.drawImage(sheet, 0, 0);
      px = g.getImageData(0, 0, W, R).data; cells = [];
      for (c = 0; c < 4 * W * R; c += 4) if (c / 4 % W < R && px[c]) cells.push(c); // the body, read off the first map: black lies outside
      var whole = function (i) { // the loss of map i over the whole body, and what drawing N places adds to it
        var sum = 0, squares = 0;
        cells.forEach(function (c) { var v = (px[c + 4 * R * i] - 1) / 127; sum += v; squares += v * v; });
        sum /= cells.length; return [sum, Math.sqrt((squares / cells.length - sum * sum) / N)];
      };
      var start = whole(20), low = start[0];
      for (c = 0; c < 20; c++) low = Math.min(low, whole(c)[0]);
      top = start[0] + 2 * start[1]; fall = top - low + 2 * start[1]; // the plot holds the descent and its noise
      gain = 13 / (start[0] - low); // a step in proportion to the scan's own fall: the same descent on a shallow valley
      again();
      if (still) { while (k <= LAST) step(); return; }
      watch = watch || new IntersectionObserver(function (seen) {
        clearInterval(timer);
        if (seen[0].isIntersecting) timer = setInterval(function () { // 60 iterations, a pause on the result, and again
          if (k > LAST + 14) again();
          if (k <= LAST) step(); else k++;
        }, 150);
      });
      watch.observe(routes);
    };
    var read = function () { // the scan's own sheets: the pair first, since a place is drawn from it
      var scan = "assets/impact/" + (place.dataset.case === "pelvis" ? "pelvis/" : "");
      pair.onload = function () { sheet.src = scan + "sampled.webp"; }; pair.src = scan + "fuse.webp";
    };
    place.addEventListener("scan", read); read();
  })();

  // ---- a registration: 24 views of an MR, from its place to the CT's, six to a row ----
  document.querySelectorAll(".settle").forEach(function (viz) {
    var range = viz.querySelector("input"), sheet = viz.querySelector("img"), chips = viz.parentNode.querySelector(".chips"), over = new Image(), path = [], k;
    var overlap = [0.69, 0.69, 0.71, 0.72, 0.73, 0.75, 0.76, 0.77, 0.78, 0.8, 0.81, 0.82, 0.83, 0.85, 0.86, 0.87, 0.88, 0.89, 0.9, 0.91, 0.92, 0.92, 0.93, 0.92]; // Dice of the liver, measured at each view over the whole volume
    var set = function () {
      var v = +range.value;
      sheet.style.translate = v % 6 * -100 / 6 + "% " + Math.floor(v / 6) * -25 + "%";
      viz.querySelector("b").textContent = overlap[v].toFixed(2);
    };
    var press = function (chip) { // what lies under the outlines
      chips.querySelectorAll("button").forEach(function (b) { b.setAttribute("aria-pressed", b === chip); });
      if (chip.dataset.src) { over.src = chip.dataset.src; sheet.after(over); } else over.remove();
    };
    range.addEventListener("input", function () { set(); press(chips.querySelector("button")); }); set(); // the MR is what moves
    for (k = 0; k < 126; k++) path.push(Math.round(23 * (k % 63 < 10 ? 0 : k % 63 < 42 ? ease((k % 63 - 10) / 32) : k % 63 < 55 || k > 62 ? 1 : 1 - ease((k % 63 - 54) / 9))));
    play(range, path, 70);
    chips.addEventListener("click", function (e) {
      var chip = e.target.closest("button");
      if (chip) { range.dispatchEvent(new Event("pointerdown")); range.value = 23; set(); press(chip); }
    });
  });

  // ---- an app to run: its command, for a terminal or for Python, or the application that opens it ----
  var word = function (s) { return /^[\w.\/-]+$/.test(s) ? s : "'" + s.replace(/'/g, "'\\''") + "'"; }; // a file's name, as a shell takes it
  // `then` is what follows the run: `score` (a reference's name, or true for a registration, scored on its own images), `spread`, and the test-time copies `tta` a single model needs for it.
  var tell = function (cmd, app, presets, files, then) {
    var pair = app.task === "registration", ref = app.ref + (!pair && presets && presets.length ? "#" + presets[0] : ""), python = cmd.dataset.way === "python", door = function (way) { return cmd.querySelector("[data-for=" + way + "] a"); };
    var named = presets && presets.length ? presets.map(function (preset) { return app.name + "#" + preset; }) : [app.name + (app.preset ? "#" + app.preset : "")];
    files = files || (pair ? ["fixed.nii.gz", "moving.nii.gz"] : ["scan.nii.gz"]); then = then || {};
    var path = function (f) { return "[Path(" + JSON.stringify(f) + ")]"; }, paths = files.map(path).join(", "), more = then.score || then.spread, lines;
    if (python) lines = ["from pathlib import Path"].concat(pair ? [
      "from impact_reg_konfai.impact_reg import ImpactRegKonfAIApp\n\napp = ImpactRegKonfAIApp()",
      "app.register(\n    " + JSON.stringify(named).replace(/","/g, '", "') + ",\n    " + paths + ',\n    output=Path("output"), ' + (then.spread ? "uncertainty=True, " : "") + "gpu=[0],\n)",
      then.score && "app.evaluate(\n    " + paths + ',\n    [Path("output/P000/Transform.h5")],\n    output=Path("evaluation"), gpu=[0],\n)',
      then.spread && 'app.uncertainty(\n    [Path("output/P000/InferenceStack.mha")],\n    output=Path("uncertainty"), gpu=[0],\n)'
    ] : [
      'from konfai_apps import KonfAIApp\n\napp = KonfAIApp(\n    "' + ref + '",\n    download=False,\n    force_update=False,\n)',
      more ? "app.pipeline(\n    [" + paths + "], gt=" + (then.score ? "[" + path(then.score) + "]" : "None") + ',\n    output=Path("output"), ' + (then.tta ? "tta=" + then.tta + ", " : "") + "uncertainty=" + (then.spread ? "True" : "False") + ", gpu=[0],\n)"
        : "app.infer(\n    [" + paths + '],\n    output=Path("output"), gpu=[0],\n)'
    ]);
    else if (pair) { var both = " -f " + word(files[0]) + " -m " + word(files[1]); lines = [
      "pip install impact-reg-konfai", "impact-reg-konfai register " + named.join(" ") + both + (then.spread ? " --uncertainty" : "") + " -o output/ --gpu 0",
      then.score && "impact-reg-konfai eval --transform output/P000/Transform.h5" + both + " -o evaluation/ --gpu 0",
      then.spread && "impact-reg-konfai uncertainty -i output/P000/InferenceStack.mha -o uncertainty/ --gpu 0"
    ]; } else lines = ["pip install konfai-apps", "konfai-apps " + (more ? "pipeline " : "infer ") + ref + files.map(function (f) { return " -i " + word(f); }).join("") + (then.score ? " --gt " + word(then.score) : "") + (then.tta ? " --tta " + then.tta : "") + (then.spread ? " -uncertainty" : "") + " -o output/"];
    var code = cmd.querySelector("pre code"); code.textContent = lines.filter(Boolean).join("\n");
    if (!python) code.replaceChildren.apply(code, code.textContent.split(/(\s)/).map(function (w) { return w.trim() ? el("span", "", w) : w; })); // a word is never cut: "-o" stays whole
    door("slicer").href = "https://github.com/vboussot/" + (pair ? "SlicerImpactReg#-quick-start-in-slicer" : "SlicerKonfAI#-quick-start");
    door("studio").dataset.studio = "?ask=" + encodeURIComponent(pair ? "Register my two scans with " + named.join(" and ") + "." : "Run " + ref + " on my scan.");
    if (door("edge")) door("edge").href = "edge.html?app=" + encodeURIComponent(app.ref);
  };
  var ways = function (cmd, again) {
    cmd.querySelector(".as").addEventListener("click", function (e) {
      var way = e.target.closest("button");
      if (!way) return;
      cmd.querySelectorAll(".as button").forEach(function (other) { other.setAttribute("aria-pressed", other === way); });
      cmd.dataset.way = way.dataset.way; again();
    });
  };

  var lit = function (viz) { viz.querySelector("input").addEventListener("input", function (e) { viz.classList.add("held"); viz.style.setProperty("--x", e.target.value + "%"); }); return viz; }; // the plane of light passes by itself until someone moves it
  document.querySelectorAll(".scan").forEach(lit);
  document.querySelectorAll(".scan + .chips").forEach(function (chips) {
    var result = chips.previousElementSibling.querySelector("img"), named = chips.previousElementSibling.querySelector("b");
    chips.addEventListener("click", function (e) { // a chip names what the plane uncovers
      var chip = e.target.closest("button");
      if (!chip) return;
      chips.querySelectorAll("button").forEach(function (b) { b.setAttribute("aria-pressed", b === chip); });
      result.src = chip.dataset.src; result.alt = named.textContent = chip.textContent;
    });
  });

  // ---- the screens: the strip and a click on a neighbour bring a screen to the middle; a click on that one opens it ----
  var reel = document.getElementById("reel");
  if (reel) (function () { // its own scope, like the canvas above
    var slides = [].slice.call(reel.children), picks = document.querySelectorAll("#strip button"), zoom = document.getElementById("zoom"), large = zoom.insertBefore(new Image(), zoom.firstChild), at = 0;
    var go = function (i) { reel.scrollTo({ left: slides[i].offsetLeft - (reel.clientWidth - slides[i].offsetWidth) / 2, behavior: still ? "auto" : "smooth" }); };
    var watch = new IntersectionObserver(function (seen) {
      seen.forEach(function (one) { if (one.isIntersecting) at = slides.indexOf(one.target); });
      picks.forEach(function (pick, i) { pick.setAttribute("aria-current", i === at); slides[i].classList.toggle("on", i === at); });
    }, { root: reel, threshold: 0.6 });
    slides.forEach(function (slide, i) {
      watch.observe(slide);
      picks[i].addEventListener("click", function () { go(i); });
      slide.querySelector("button").addEventListener("click", function () {
        if (i !== at) return go(i);
        var shown = slide.querySelector("img");
        large.src = shown.currentSrc; large.alt = shown.alt; zoom.showModal();
      });
    });
    zoom.addEventListener("click", function () { zoom.close(); }); // anywhere: the picture, its ground, the cross
  })();

  // ---- copy: a button on every code block of the inner pages ----
  var status = document.createElement("span"); // what a screen reader hears after a copy
  status.className = "vh"; status.setAttribute("role", "status"); document.body.appendChild(status);
  var said = 0, announce = function (text) { // emptied first, so the same words are heard again
    clearTimeout(said); status.textContent = "";
    said = setTimeout(function () { status.textContent = text; said = setTimeout(function () { status.textContent = ""; }, 1500); }, 50);
  };
  var copy = function (button, text) {
    var label = button.label = button.label || button.textContent, done = function () {
      button.classList.add("done"); button.textContent = "Copied"; announce("Copied to the clipboard");
      clearTimeout(button.reset);
      button.reset = setTimeout(function () { button.textContent = label; button.classList.remove("done"); }, 1500);
    };
    if (navigator.clipboard) navigator.clipboard.writeText(text).then(done, function () {});
  };
  var copyable = function (pre) {
    var b = document.createElement("button"); b.type = "button"; b.className = "copy-btn"; b.textContent = "Copy";
    b.addEventListener("click", function () { copy(b, pre.querySelector("code") ? pre.querySelector("code").innerText : pre.innerText.replace(/Cop(y|ied)$/, "")); });
    pre.appendChild(b);
  };
  document.querySelectorAll(".inner pre").forEach(copyable);

  // ---- the published apps. Nothing about an app is written on this site: a tile is drawn from its repository on Hugging Face, by the rules of "How it appears" in the docs (usage/packaging-apps) ----
  var HUB = "https://huggingface.co/", quiet = { referrerPolicy: "no-referrer" }, OURS = /^(VBoussot|HCedric|fideus-labs)\//; // whose code this project vouches for: the other authors stand apart
  var answer = function (r) { if (!r.ok) throw r.status; return r.json(); };
  var el = function (name, cls, text) { var e = document.createElement(name); if (cls) e.className = cls; if (text) e.textContent = text; return e; }; // what an author wrote only ever enters as text
  var sentence = function (html) { // the first one of a description, which may hold HTML
    var said = new DOMParser().parseFromString((typeof html === "string" ? html : "").replace(/<br\s*\/?>/g, " "), "text/html").body.textContent.replace(/\s+/g, " ").trim();
    return (said.match(/^.{12,130}?\.(?= |$)/) || [said.length > 130 ? said.slice(0, 129) + "…" : said])[0];
  };
  var SCANS = { CT: /\bCT\b/i, CBCT: /\bCBCT\b/i, MR: /\bMRI?\b/i, PET: /\bPET\b/i, ultrasound: /ultrasound/i, "X-ray": /\bx-?ray|radiograph/i, microscopy: /microscop|histolog|fluorescen|H&E/i, photograph: /photograph|fundus|dermoscop|\w+oscopy frame/i }; // as an input's name says them
  var scans = function (said) { return Object.keys(SCANS).filter(function (s) { return SCANS[s].test(said); }); };
  var picture = function (src, alt) { var img = new Image(); img.alt = alt || ""; img.referrerPolicy = "no-referrer"; img.src = src; return img; };
  var draw = function (app) { // the result under the plane of light. Past the plane, the app's scan, or the result in grey; a picture of a whole body passes under the plane itself. Without a picture, the app's name in the colours of its structures
    var viz = el("div", "viz scan" + (app.input ? " both" : "") + (app.ratio > 2 ? " couch" : "")), body = el("i"), range = el("input"), tones = Object.values(app.said.terminology || {}).map(function (t) { return t.color; }).filter(function (c) { return /^#[0-9a-f]{6}$/i.test(c); }).slice(0, 12);
    range.type = "range"; range.value = 56; range.setAttribute("aria-label", "Move the plane of light"); viz.style.setProperty("--r", app.ratio || 2);
    if (app.preview) body.append(picture(app.preview, "A result of " + app.title), picture(app.input || app.preview));
    else { body.className = "word"; body.style.setProperty("--n", Math.max(6, app.name.length)); if (tones.length > 1) body.style.setProperty("--tones", tones.join(",")); body.append(el("span", "", app.name), el("span", "", app.name)); body.lastChild.ariaHidden = true; }
    body.append(range); viz.append(body); if (app.input) viz.append(el("b", "", app.names[0]), el("b", "", app.names[1]));
    return lit(viz);
  };
  var plain = function (text) { return text.toLowerCase().replace(/[^a-z0-9.]+/g, " ").replace(/\bmri\b/g, "mr").trim(); };
  var about = function (app) { return app.line + (app.reads.length ? " Reads " + app.reads.join(", ").replace(/, (\w+)$/, " or $1") + "." : ""); };
  var appsOf = function (model) { // the apps of a repository, each from its app.json, asked once
    var card = model.cardData || {}, title = String(card.title || model.id.split("/")[1]);
    return model.said = model.said || Promise.all(model.apps.map(function (name) {
      var at = HUB + model.id + "/resolve/main/" + name + "/", own = function (stem) { var f = [stem + ".webp", stem + ".png"].filter(function (f) { return model.files.indexOf(name + "/" + f) >= 0; })[0]; return f && at + f; };
      return fetch(at + "app.json", quiet).then(answer).then(function (said) {
        if (!said.display_name || said.legacy === true) throw 0; // konfai-apps would not load the first, nor list the second
        var first = function (slots, k) { return String((Object.values(slots || {})[k || 0] || {}).display_name || ""); }, pair = said.task === "registration", slots = Object.values(said.inputs || {}).map(function (slot) { return slot.display_name; }).join(" "), reads = scans(slots); if (!reads.length) reads = scans((model.tags || []).join(" "));
        var app = { ref: model.id + ":" + name, name: name, title: title, said: said, task: /^(segmentation|synthesis|registration)$/.test(said.task) ? said.task : "app", line: sentence(said.short_description), reads: pair ? [] : reads,
          have: pair ? ["pair"] : reads, preset: pair && Object.keys(said.presets || {}).filter(function (p) { return /^[\w.-]+$/.test(p); })[0],
          preview: own("preview"), input: own("preview_input"), offers: ["Evaluation", "Uncertainty"].filter(function (part) { return model.files.some(function (f) { return f.indexOf(name + "/" + part) === 0 && /\.yml$/.test(f); }); }), names: pair ? [first(said.inputs, 1), first(said.inputs)] : [first(said.outputs), first(said.inputs)] };
        app.words = " " + plain([app.ref, title, app.task, pair ? "align two scans" : "", app.line, reads.join(" ")].concat(Object.keys(said.presets || {}), Object.values(said.terminology || {}).map(function (t) { return t.name; })).join(" "));
        return app;
      }).catch(function () {}); // an app.json that does not load leaves its app out
    })).then(function (apps) { return apps.filter(Boolean).sort(function (a, b) { return !!b.preview - !!a.preview; }); }); // the app with a picture speaks for its repository
  };
  var kind = function (app) { return app.task.replace(/^./, function (c) { return c.toUpperCase(); }) + " · " + app.ref.split("/")[0]; };
  var face = function (tile, app) { return app.preview || !tile.apps[0].preview ? app : tile.apps[0]; }; // an app without a picture of its own takes its repository's
  var tileOf = function (model, n) { // a repository: its picture, its name, its apps as chips. Resolves once the pictures gave their shape
    return appsOf(model).then(function (apps) {
      return Promise.all(apps.map(function (app) {
        return app.preview && new Promise(function (done) { var img = picture(app.preview); img.onload = function () { app.ratio = img.naturalWidth / img.naturalHeight; done(); }; img.onerror = function () { app.preview = ""; done(); }; });
      })).then(function () {
        if (!apps.length) return null;
        var tile = el("article", "app k-card hue-" + ["apps", "studio", "edge", "mcp", "scout", "engine"][n % 6] + (apps[0].ratio > 2 ? " wide" : "")), what = el("div", "what"), picks = el("div", "picks chips"), h = el("h3"), name = el("button", "", apps[0].title);
        tile.apps = apps; name.type = "button"; name.setAttribute("aria-haspopup", "dialog"); h.append(name);
        what.append(el("span", "k-kicker", kind(apps[0])), h, el("p", "", String((model.cardData || {}).short_description || about(apps[0])).slice(0, 130)));
        apps.forEach(function (app) { var b = el("button", "", app.name); b.type = "button"; b.app = app; picks.append(b); });
        tile.append(draw(apps[0]), what); if (apps.length > 1) tile.append(picks); return tile;
      });
    });
  };
  var shelf = document.querySelector(".shelf"), bench = document.getElementById("bench"), listed;
  var hub = function () { return listed = listed || fetch(HUB + "api/models?filter=konfai&sort=downloads&direction=-1&expand[]=siblings&expand[]=tags&expand[]=cardData&limit=1000", quiet).then(answer).then(function (models) { // `filter`: the API ignores `library`
    return models.filter(function (model) {
      model.files = model.siblings.map(function (f) { return f.rfilename; });
      model.apps = model.files.filter(function (f) { return /^[\w.-]+\/app\.json$/.test(f); }).map(function (f) { return f.split("/")[0]; }); // an app is a folder that holds an app.json
      return model.apps.length;
    });
  }); };
  var gallery = function (whose) { return hub().then(function (models) { return Promise.all(models.filter(whose).slice(0, 40).map(tileOf)); }).then(function (tiles) { return tiles.filter(Boolean); }); };
  var ours = function (model) { return OURS.test(model.id); };

  // ---- the gallery: a search and a scan leave the apps that match; a click opens an app and asks where to run it ----
  if (shelf) (function () {
    var racks = shelf.querySelectorAll(".apps"), have = shelf.querySelector(".have"), find = document.getElementById("find"), count = shelf.querySelector("[role=status]"), tiles = [], scan = "", words = [];
    var box = document.getElementById("open"), cmd = document.getElementById("cmd"), part = function (s) { return box.querySelector(s); }, now = null, tile = null, shown = null;
    var fits = function (app) { return (!scan || app.have.indexOf(scan) >= 0) && words.every(function (w) { return app.words.indexOf(w.length < 4 ? " " + w : w) >= 0; }); }; // a short word starts one: "CT" is not in "structures"
    var sort = function () {
      var apps = 0, repos = 0;
      tiles.forEach(function (tile) {
        var left = tile.apps.filter(fits).length; apps += left; repos += !!left;
        tile.classList.toggle("off", !left); tile.querySelectorAll(".picks button").forEach(function (b) { b.hidden = !fits(b.app); });
      });
      racks[0].querySelector(".yours").classList.toggle("off", !!(words.length || scan));
      racks[1].parentNode.hidden = !racks[1].querySelector(".app:not(.off)");
      count.textContent = apps ? apps + (apps > 1 ? " apps" : " app") + " in " + repos + " Hugging Face " + (repos > 1 ? "repositories" : "repository") : "No app matches. Try an organ, a scan or a method.";
    };
    var moved = function () { if (document.startViewTransition && !still) document.startViewTransition(sort); else sort(); };
    var offer = function () { // a chip per kind of scan some app reads
      var all = [].concat.apply([], tiles.map(function (tile) { return [].concat.apply([], tile.apps.map(function (app) { return app.have; })); }));
      have.querySelectorAll("button + button").forEach(function (b) { b.remove(); });
      Object.keys(SCANS).concat("pair").filter(function (s) { return all.indexOf(s) >= 0; }).forEach(function (s) { var b = el("button", "", s === "pair" ? "Two scans to align" : s); b.type = "button"; b.dataset.have = s; b.setAttribute("aria-pressed", s === scan); have.append(b); });
    };
    var fill = function (rack, whose) { return gallery(whose).then(function (found) { rack.querySelectorAll(".wait").forEach(function (w) { w.remove(); }); rack.prepend.apply(rack, found); tiles = tiles.concat(found); if (found.length) { offer(); sort(); } }); };

    var named = function (ref) { var u = new URL(location.href); if (ref) u.searchParams.set("app", ref); else u.searchParams.delete("app"); history.replaceState(null, "", u); }; // a link to the app, while it is open
    var pick = function (app) {
      now = app; if (shown !== face(tile, app)) { shown = face(tile, app); part(".face").replaceChildren(draw(shown)); }
      part(".picks").querySelectorAll("button").forEach(function (b) { b.setAttribute("aria-pressed", b.app === app); });
      part(".says").textContent = about(app); tell(cmd, app); named(app.ref); part(".hub").href = "https://huggingface.co/" + app.ref.replace(":", "/tree/main/");
    };
    var open = function (from, app) {
      var show = function () {
        tile = from; shown = null; box.className = tile.className.match(/hue-\w+/)[0];
        part(".k-kicker").textContent = kind(app); part("h3").textContent = app.title;
        part(".picks").replaceChildren.apply(part(".picks"), tile.apps.length > 1 ? tile.apps.map(function (one) { var b = el("button", "", one.name); b.type = "button"; b.app = one; return b; }) : []);
        part("[data-way=edge]").hidden = !OURS.test(app.ref); if (cmd.dataset.way === "edge" && !OURS.test(app.ref)) part("[data-way=terminal]").click();
        pick(app); box.showModal();
      }, card = from.querySelector(".viz");
      if (!document.startViewTransition || still) return show();
      card.style.viewTransitionName = "face"; // the picture of the card grows into the window's
      document.startViewTransition(function () { card.style.viewTransitionName = ""; show(); part(".face").style.viewTransitionName = "face"; }).finished.then(function () { part(".face").style.viewTransitionName = ""; });
    };
    ways(cmd, function () { if (now) tell(cmd, now); });
    part(".picks").addEventListener("click", function (e) { var b = e.target.closest("button"); if (b) pick(b.app); });
    box.addEventListener("click", function (e) { if (e.target === box || e.target.closest(".shut")) box.close(); }); // its ground, or the cross
    box.addEventListener("close", function () { named(""); });
    shelf.addEventListener("click", function (e) { var from = e.target.closest(".app"), b = e.target.closest(".picks button"); if (from && from.apps) open(from, b ? b.app : from.apps.filter(fits)[0]); });
    shelf.addEventListener("pointermove", function (e) { // on a card, the plane of light follows the pointer
      var viz = e.pointerType === "mouse" && e.target.closest(".app .viz"), r = viz && viz.firstElementChild && viz.getBoundingClientRect();
      if (r) { viz.classList.add("held"); viz.style.setProperty("--x", Math.max(0, Math.min(100, 100 * (e.clientX - r.left) / r.width)) + "%"); }
    }, { passive: true });
    have.addEventListener("click", function (e) {
      var chip = e.target.closest("button");
      if (!chip) return;
      this.querySelectorAll("button").forEach(function (other) { other.setAttribute("aria-pressed", other === chip); });
      scan = chip.dataset.have; moved();
    });
    find.addEventListener("input", function () { words = plain(find.value).split(" ").filter(Boolean); sort(); });
    fill(racks[0], ours).then(function () { return fill(racks[1], function (model) { return !ours(model); }); }).catch(function () {}).then(function () { // the Hub does not answer: what came before stays
      if (!tiles.length) shelf.classList.add("down");
      var asked = new URLSearchParams(location.search).get("app");
      tiles.forEach(function (tile) { tile.apps.forEach(function (app) { if (app.ref === asked && !box.open) open(tile, app); }); });
    });
  })();

  // ---- KonfAI Edge, drawn as the browser tab it runs in: a tab per method, the app in the address, its images and its preset over a result ----
  if (bench) Promise.all([gallery(ours), fetch("apps.html").then(function (r) { return r.text(); })]).then(function (got) { // the tiles of the gallery, and its command block
    var tiles = got[0], cmd = document.importNode(new DOMParser().parseFromString(got[1], "text/html").getElementById("cmd"), true), part = function (s) { return bench.querySelector(s); }, form = part("form"), tabs = part(".tabs"), apps = part(".app"), inputs = part(".inputs"), presets = part(".preset"), screen = part(".screen");
    var asked = new URLSearchParams(location.search).get("app"), now = null, tile = null, shown = null, live = null;
    var then = part(".then"), taken = function (set) { return [].map.call(set.querySelectorAll(":checked"), function (box) { return box.value; }); };
    var options = function (set, name, list, first) { // one chip per choice, the `first` ones taken; one alone can be when that is 1
      set.querySelector(".opts").replaceChildren.apply(set.querySelector(".opts"), list.map(function (value, i) {
        var label = el("label"), box = el("input"); box.type = first === 1 ? "radio" : "checkbox"; box.name = name; box.value = value; box.checked = i < first;
        label.append(box, el("span", "", value.split(":").pop())); return label;
      }));
    };
    var drop = function (title) {
      var label = el("label", "drop"), file = el("input"), empty = "Drop or choose a file", name = el("small", "", empty);
      file.type = "file"; file.dataset.name = title.toLowerCase() + ".nii.gz";
      file.addEventListener("change", function () { name.textContent = file.files[0] ? file.files[0].name : empty; label.classList.toggle("set", !!file.files[0]); again(); });
      ["dragenter", "dragleave", "drop"].forEach(function (on) { file.addEventListener(on, function () { label.classList.toggle("over", on === "dragenter"); }); }); // the field itself takes the file
      label.append(el("b", "", title), name, file); return label;
    };
    var names = function (set) { return [].map.call(set.querySelectorAll("[type=file]"), function (i) { return i.files[0] ? i.files[0].name : i.dataset.name; }); };
    var reference = drop("Reference");
    var again = function () {
      var pair = now.task === "registration", said = now.said, models = (said.models || []).length, runs = taken(presets), score = taken(then).indexOf("Evaluation") >= 0, spread = taken(then).indexOf("Uncertainty") >= 0;
      if (score && !pair) { if (!reference.isConnected) then.append(reference); } else reference.remove();
      then.querySelector("small").textContent = [score && (pair ? "Scores the moved image against the fixed one." : "Scores the result against your reference."), spread && (pair ? "Maps where two presets or more disagree." : "Maps where " + (models > 1 ? "the app's " + models + " models" : "flipped copies of the scan") + " disagree.")].filter(Boolean).join(" ");
      presets.querySelector("small").textContent = runs.length === 1 ? sentence(said.presets[runs[0]].description) : "";
      tell(cmd, now, runs, names(inputs), { score: score && (pair || names(then)[0]), spread: spread, tta: spread && !pair && models < 2 && said.tta });
    };
    var ensemble = function () { options(presets, "preset", Object.keys(now.said.presets || {}), now.task === "registration" && taken(then).indexOf("Uncertainty") >= 0 ? 2 : 1); }; // a registration's uncertainty is the spread of several presets
    var choose = function () { // an app of the method
      var at = taken(apps)[0].split(":"), pair;
      now = tile.apps.filter(function (app) { return app.name === at[1]; })[0]; pair = now.task === "registration";
      part(".address code").textContent = now.ref; apps.querySelector("small").textContent = about(now);
      if (live) { // a fresh element per app: it names a repository and an app, and would load each change on its own
        var page = el("konfai-app"); page.setAttribute("repo", at[0]); page.setAttribute("app", at[1]); page.setAttribute("theme", "dark");
        live.replaceWith(page); live = page; return;
      }
      if (shown !== face(tile, now)) { shown = face(tile, now); screen.replaceChildren(draw(shown)); if (shown.preview) screen.append(el("figcaption", "", "A result of " + shown.title)); }
      if (names(inputs).length !== (pair ? 2 : 1)) inputs.lastElementChild.replaceChildren.apply(inputs.lastElementChild, (pair ? ["Fixed", "Moving"] : ["Scan"]).map(drop));
      inputs.querySelector("legend").textContent = pair ? "Your two scans" : "Your image";
      options(then, "then", now.offers, 0); then.hidden = !now.offers.length; ensemble(); presets.hidden = !taken(presets).length; again();
    };
    var open = function (to, app) { // a method: its colour, its apps
      var list = to.apps.map(function (app) { return app.ref; });
      tile = to; tabs.querySelectorAll("button").forEach(function (tab, i) { tab.setAttribute("aria-pressed", tiles[i] === tile); if (tiles[i] === tile) tabs.scrollTo({ left: tab.offsetLeft - 60, behavior: still ? "auto" : "smooth" }); });
      bench.className = tile.className.match(/hue-\w+/)[0] + (live ? " live" : "");
      options(apps, "app", list, 1); apps.querySelector(".opts").hidden = list.length < 2;
      apps.querySelectorAll("input")[Math.max(0, list.indexOf(app))].checked = true; choose();
    };
    tiles.forEach(function (tile) {
      var tab = el("button", tile.className.match(/hue-\w+/)[0]), face = tile.apps[0].preview;
      tab.type = "button"; if (face) tab.append(picture(face)); tab.append(el("span", "", tile.apps[0].title)); tabs.append(tab);
      tab.addEventListener("click", function () { open(tile); });
    });
    var first = tiles.filter(function (tile) { return tile.apps.some(function (app) { return app.ref === asked; }); })[0]; // only an app of the gallery
    bench.hidden = false;
    apps.addEventListener("change", choose);
    presets.addEventListener("change", function (e) { if (e.target.type === "checkbox" && taken(presets).length < 2) e.target.checked = true; again(); });
    then.addEventListener("change", function (e) { if (e.target.value === "Uncertainty") ensemble(); if (e.target.type === "checkbox") again(); });
    form.addEventListener("submit", function (e) { e.preventDefault(); });
    part(".run .fill").addEventListener("click", function (e) { copy(e.currentTarget, cmd.querySelector("pre code").textContent); });
    cmd.querySelectorAll("[data-way=edge], [data-for=edge]").forEach(function (own) { own.remove(); }); ways(cmd, again); bench.append(cmd);
    open(first || tiles[0], asked);
    if (edge) return import(edge.replace(/\/$/, "") + "/js/konfai-elements.js").then(function () { // the application itself, from its own address
      live = cmd; bench.classList.add("live"); // it takes the place of the command
      inputs.remove(); presets.remove(); then.remove(); part(".run").remove(); screen.remove(); choose();
    });
  }).catch(function () { bench.hidden = !bench.querySelector(".tabs button"); });

  // ---- the reading line in the bar, the thread through the chapters, and the light under the pointer on a card ----
  var page = document.documentElement, ticking = false, tale = document.getElementById("tale"), chapters = tale ? [].slice.call(tale.querySelectorAll(".ch")) : [];
  var read = function () {
    ticking = false;
    var max = page.scrollHeight - innerHeight;
    page.style.setProperty("--read", max > 0 ? Math.min(1, scrollY / max).toFixed(4) : 0);
    if (!tale) return;
    var eye = innerHeight * 0.5, told = tale.querySelector(".thread").getBoundingClientRect(); // the thread is lit down to the middle of the window
    tale.style.setProperty("--told", Math.max(0, Math.min(1, (eye - told.top) / told.height)).toFixed(4));
    chapters.forEach(function (ch, i) {
      var top = ch.getBoundingClientRect().top, next = chapters[i + 1];
      ch.classList.toggle("seen", top < eye); ch.classList.toggle("on", top < eye && !(next && next.getBoundingClientRect().top < eye));
    });
  };
  addEventListener("scroll", function () { if (!ticking) { ticking = true; requestAnimationFrame(read); } }, { passive: true });
  read();
  document.addEventListener("pointermove", function (e) {
    var card = e.target.closest && e.target.closest(".k-card, .stage");
    if (!card) return;
    var r = card.getBoundingClientRect();
    card.style.setProperty("--mx", e.clientX - r.left + "px"); card.style.setProperty("--my", e.clientY - r.top + "px");
  }, { passive: true });
})();
