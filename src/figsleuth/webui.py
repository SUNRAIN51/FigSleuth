"""Zero-dependency local drag-and-drop Web UI for FigSleuth (`figsleuth ui`).

100% offline & local (binds to 127.0.0.1 by default). Uses only Python's standard
library `ThreadingHTTPServer` so FigSleuth keeps its lightweight pure-CPU footprint
without FastAPI, Gradio, or Streamlit dependencies.
"""

from __future__ import annotations

import atexit
import base64
import html
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from figsleuth.models import AuditConfig, Severity
from figsleuth.pipeline import audit_paths
from figsleuth.report import export_csv_report, export_html_report

ALLOWED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
MAX_UPLOAD_BYTES = 180 * 1024 * 1024  # 180 MB total JSON request cap


def _safe_filename(raw_name: str, idx: int) -> str:
    base = Path(raw_name or f"upload_{idx}.pdf").name
    cleaned = re.sub(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+", "_", base).strip("._")
    if not cleaned:
        cleaned = f"upload_{idx}.pdf"
    suffix = Path(cleaned).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ValueError(f"Unsupported file type '{suffix or 'none'}' for '{base}'")
    return cleaned


class _JobStore:
    """Thread-safe in-memory store for background local scan jobs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._root_tmp = Path(tempfile.mkdtemp(prefix="figsleuth_ui_"))
        atexit.register(self.cleanup)

    def cleanup(self) -> None:
        try:
            if self._root_tmp.exists():
                shutil.rmtree(self._root_tmp, ignore_errors=True)
        except Exception:
            pass

    def create_job(
        self,
        uploaded_files: list[tuple[str, bytes]],
        config: AuditConfig,
    ) -> str:
        job_id = uuid.uuid4().hex[:12]
        job_dir = self._root_tmp / job_id
        in_dir = job_dir / "inputs"
        out_dir = job_dir / "out"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        saved_paths: list[Path] = []
        used_names: set[str] = set()
        for idx, (fname, data) in enumerate(uploaded_files, start=1):
            safe = _safe_filename(fname, idx)
            if safe in used_names:
                stem, suf = Path(safe).stem, Path(safe).suffix
                safe = f"{stem}_{idx}{suf}"
            used_names.add(safe)
            dest = in_dir / safe
            dest.write_bytes(data)
            saved_paths.append(dest)

        job_rec: dict[str, Any] = {
            "job_id": job_id,
            "status": "running",
            "started_at": time.perf_counter(),
            "elapsed_ms": 0.0,
            "file_names": [p.name for p in saved_paths],
            "summary": None,
            "error": None,
            "html_path": out_dir / "figsleuth_report.html",
            "csv_path": out_dir / "figsleuth_report.csv",
            "json_path": out_dir / "figsleuth_report.json",
        }
        with self._lock:
            self._jobs[job_id] = job_rec

        worker = threading.Thread(
            target=self._run_job,
            args=(job_id, saved_paths, config),
            daemon=True,
        )
        worker.start()
        return job_id

    def _run_job(self, job_id: str, paths: list[Path], config: AuditConfig) -> None:
        t0 = time.perf_counter()
        try:
            report, panel_map = audit_paths(paths, config)
            with self._lock:
                rec = self._jobs[job_id]
                html_path = rec["html_path"]
                csv_path = rec["csv_path"]
                json_path = rec["json_path"]
            export_html_report(report, panel_map, html_path)
            export_csv_report(report, csv_path)
            json_path.write_text(
                json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            with self._lock:
                rec = self._jobs[job_id]
                rec["status"] = "done"
                rec["elapsed_ms"] = elapsed
                rec["summary"] = report.summary
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            with self._lock:
                rec = self._jobs[job_id]
                rec["status"] = "error"
                rec["elapsed_ms"] = elapsed
                rec["error"] = str(exc)

    def get_public(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            elapsed = (
                round((time.perf_counter() - rec["started_at"]) * 1000.0, 1)
                if rec["status"] == "running"
                else rec["elapsed_ms"]
            )
            return {
                "job_id": rec["job_id"],
                "status": rec["status"],
                "elapsed_ms": elapsed,
                "file_names": list(rec["file_names"]),
                "summary": rec["summary"],
                "error": rec["error"],
            }

    def get_artifact(self, job_id: str, kind: str) -> Path | None:
        key_map = {"html": "html_path", "csv": "csv_path", "json": "json_path"}
        key = key_map.get(kind)
        if not key:
            return None
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None or rec["status"] != "done":
                return None
            p = rec[key]
            return p if isinstance(p, Path) and p.is_file() else None


def _render_ui_html(version: str) -> str:
    v_esc = html.escape(version)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>FigSleuth Local Studio — Offline Biomedical Figure Forensics</title>
<style>
  :root {{
    --bg: #0b1120; --surface: #111827; --surface2: #1e293b; --border: #263248;
    --text: #e2e8f0; --muted: #94a3b8; --cyan: #38bdf8; --green: #22c55e;
    --red: #f43f5e; --amber: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  .wrap {{ max-width: 1240px; margin: 0 auto; padding: 24px 20px 56px; }}
  .top {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 18px; }}
  .brand h1 {{ margin: 0; font-size: 1.55rem; letter-spacing: -0.02em; }}
  .brand .sub {{ color: var(--muted); font-size: 0.86rem; margin-top: 3px; }}
  .pill-safe {{ display: inline-flex; align-items: center; gap: 6px; background: rgba(34,197,94,0.12); color: #bbf7d0; border: 1px solid rgba(34,197,94,0.4); border-radius: 999px; padding: 4px 11px; font-size: 0.78rem; font-weight: 600; }}
  .btn {{ background: var(--surface2); color: var(--text); border: 1px solid var(--border); padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 0.85rem; font-weight: 600; text-decoration: none; display: inline-flex; align-items: center; gap: 6px; }}
  .btn:hover {{ border-color: var(--cyan); color: #fff; }}
  .btn-primary {{ background: linear-gradient(135deg, #0284c7, #2563eb); border-color: #38bdf8; color: #fff; padding: 10px 20px; font-size: 0.92rem; }}
  .btn-primary:hover {{ filter: brightness(1.1); }}
  .btn-primary:disabled {{ opacity: 0.45; cursor: not-allowed; filter: none; }}
  .btn-lang {{ border-color: rgba(56,189,248,0.5); color: #bae6fd; background: rgba(56,189,248,0.12); }}
  .panel {{ background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 20px; margin-bottom: 18px; }}
  .dropzone {{ border: 2px dashed #334155; border-radius: 12px; padding: 36px 20px; text-align: center; cursor: pointer; transition: border-color 0.15s ease, background 0.15s ease; background: #0d1526; }}
  .dropzone.dragover, .dropzone:hover {{ border-color: var(--cyan); background: rgba(56,189,248,0.07); }}
  .dropzone .icon {{ font-size: 2.3rem; margin-bottom: 8px; }}
  .dropzone .title {{ font-size: 1.05rem; font-weight: 700; color: #f8fafc; }}
  .dropzone .hint {{ color: var(--muted); font-size: 0.84rem; margin-top: 6px; }}
  .file-list {{ margin-top: 14px; display: grid; gap: 8px; }}
  .file-row {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; background: #0d1526; border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; font-size: 0.85rem; }}
  .file-meta {{ color: var(--muted); font-size: 0.78rem; margin-left: 8px; }}
  .rm-btn {{ background: transparent; color: #fda4af; border: 1px solid rgba(244,63,94,0.35); border-radius: 6px; padding: 2px 8px; cursor: pointer; font-size: 0.76rem; }}
  .rm-btn:hover {{ background: rgba(244,63,94,0.2); }}
  .opts {{ display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin-top: 16px; padding-top: 14px; border-top: 1px solid var(--border); font-size: 0.85rem; }}
  .chk {{ display: inline-flex; align-items: center; gap: 6px; cursor: pointer; color: #cbd5e1; }}
  .chk input {{ accent-color: var(--cyan); width: 15px; height: 15px; }}
  select.ctrl {{ background: var(--surface2); color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 6px 10px; font-size: 0.83rem; }}
  .run-bar {{ display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px; margin-top: 16px; }}
  .status-box {{ display: none; padding: 14px 16px; border-radius: 10px; background: #0d1526; border: 1px solid rgba(56,189,248,0.4); margin-top: 14px; font-size: 0.88rem; }}
  .status-box.show {{ display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px; }}
  .status-box.err {{ border-color: rgba(244,63,94,0.6); color: #fecdd3; background: rgba(244,63,94,0.08); }}
  .spinner {{ display: inline-block; width: 16px; height: 16px; border: 2px solid rgba(56,189,248,0.3); border-top-color: var(--cyan); border-radius: 50%; animation: spin 0.8s linear infinite; vertical-align: middle; margin-right: 8px; }}
  @keyframes spin {{ to {{ transform: rotate(360deg); }} }}
  .result-wrap {{ display: none; }}
  .result-wrap.show {{ display: block; }}
  .result-bar {{ display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }}
  .kpi-strip {{ display: flex; gap: 10px; flex-wrap: wrap; font-size: 0.83rem; }}
  .kpi-pill {{ background: #0d1526; border: 1px solid var(--border); border-radius: 999px; padding: 4px 11px; }}
  .kpi-pill.t1 {{ border-color: rgba(244,63,94,0.5); color: #fecdd3; }}
  .kpi-pill.t2 {{ border-color: rgba(245,158,11,0.45); color: #fde68a; }}
  .report-frame {{ width: 100%; height: 82vh; min-height: 640px; border: 1px solid var(--border); border-radius: 12px; background: #0b1120; }}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div class="brand">
      <h1>&#128269; <span data-i18n="title">FigSleuth Local Studio</span></h1>
      <div class="sub">v{v_esc} &middot; <span data-i18n="subtitle">Drag-and-drop biomedical PDF &amp; figure duplication screener</span></div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <span class="pill-safe" data-i18n="badge_local">&#128274; 100% Local &middot; Zero Cloud Upload</span>
      <button class="btn btn-lang" id="lang-btn" onclick="toggleLang()">&#127760; 切换中文</button>
    </div>
  </header>

  <section class="panel" id="upload-panel">
    <div class="dropzone" id="dropzone" onclick="document.getElementById('file-input').click()">
      <div class="icon">&#128196;</div>
      <div class="title" data-i18n="drop_title">Drop PDF manuscripts or figure images here, or click to browse</div>
      <div class="hint" data-i18n="drop_hint">Supports single PDFs, multi-paper cross-checking, and PNG / JPG / TIFF figures. Everything stays on your computer.</div>
      <input type="file" id="file-input" multiple accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff,.bmp,.webp" style="display:none;" />
    </div>

    <div class="file-list" id="file-list"></div>

    <div class="opts">
      <label class="chk"><input type="checkbox" id="opt-wb" checked /><span data-i18n="opt_wb">Dense Western Blot Matcher</span></label>
      <label class="chk"><input type="checkbox" id="opt-t1" /><span data-i18n="opt_t1">Tier-1 High-Suspicion Only</span></label>
      <label class="chk"><input type="checkbox" id="opt-cm" /><span data-i18n="opt_cm">Intra-Panel Copy-Move (Experimental)</span></label>
      <label class="chk"><input type="checkbox" id="opt-charts" /><span data-i18n="opt_charts">Include Charts</span></label>
      <label class="chk">
        <span data-i18n="opt_vlm">Optional VLM Critic:</span>
        <select class="ctrl" id="opt-vlm">
          <option value="" data-i18n="vlm_off">Off (100% Offline CPU)</option>
          <option value="zhipu">Zhipu GLM-4V-Flash (Free)</option>
          <option value="gemini">Gemini 2.5 Flash</option>
          <option value="openai">OpenAI GPT-4.1-mini</option>
          <option value="anthropic">Claude Sonnet</option>
          <option value="ollama">Local Ollama (Private)</option>
        </select>
      </label>
    </div>

    <div class="run-bar">
      <div style="color:var(--muted);font-size:0.82rem;" id="file-count-hint" data-i18n="no_files">No files selected yet.</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="btn" id="clear-btn" onclick="clearFiles()" data-i18n="btn_clear" style="display:none;">Clear</button>
        <button class="btn btn-primary" id="scan-btn" onclick="startScan()" disabled data-i18n="btn_scan">&#128269; Start Forensic Scan</button>
      </div>
    </div>

    <div class="status-box" id="status-box"></div>
  </section>

  <section class="panel result-wrap" id="result-wrap">
    <div class="result-bar">
      <div class="kpi-strip" id="kpi-strip"></div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <a class="btn" id="btn-open-tab" href="#" target="_blank" data-i18n="btn_open_tab">&#128196; Open Full Report &#8599;</a>
        <a class="btn" id="btn-dl-html" href="#" download data-i18n="btn_dl_html">&#128190; HTML</a>
        <a class="btn" id="btn-dl-csv" href="#" download data-i18n="btn_dl_csv">&#128202; CSV</a>
        <a class="btn" id="btn-dl-json" href="#" download data-i18n="btn_dl_json">&#123;&#125; JSON</a>
      </div>
    </div>
    <iframe class="report-frame" id="report-frame" title="FigSleuth Forensic Report"></iframe>
  </section>
</div>

<script>
const FILES = [];
let POLL_TIMER = null;
let LANG = 'en';

const UI_TEXT = {{
  en: {{
    title: 'FigSleuth Local Studio',
    subtitle: 'Drag-and-drop biomedical PDF & figure duplication screener',
    badge_local: '🔒 100% Local · Zero Cloud Upload',
    lang_btn: '🌐 切换中文',
    drop_title: 'Drop PDF manuscripts or figure images here, or click to browse',
    drop_hint: 'Supports single PDFs, multi-paper cross-checking, and PNG / JPG / TIFF figures. Everything stays on your computer.',
    opt_wb: 'Dense Western Blot Matcher',
    opt_t1: 'Tier-1 High-Suspicion Only',
    opt_cm: 'Intra-Panel Copy-Move (Experimental)',
    opt_charts: 'Include Charts',
    opt_vlm: 'Optional VLM Critic:',
    vlm_off: 'Off (100% Offline CPU)',
    no_files: 'No files selected yet.',
    files_ready: '{{n}} file(s) ready ({{mb}} MB)',
    btn_clear: 'Clear',
    btn_scan: '🔍 Start Forensic Scan',
    btn_open_tab: '📄 Open Full Report ↗',
    btn_dl_html: '💾 HTML',
    btn_dl_csv: '📊 CSV',
    btn_dl_json: '{{}} JSON',
    scanning: 'Running offline forensic scan on {{n}} file(s)... ({{s}}s)',
    uploading: 'Encoding {{n}} file(s) for local scan...',
    scan_failed: 'Scan failed: ',
    rm: 'Remove',
    kpi_panels: 'Panels',
    kpi_t1: 'Tier 1 Anomalies',
    kpi_t2: 'Tier 2 Same-Field',
    kpi_time: 'Runtime',
  }},
  zh: {{
    title: 'FigSleuth 本地可视化取证工作台',
    subtitle: '拖拽 PDF 论文或实验图片即可完成 100% 离线图像查重',
    badge_local: '🔒 100% 本地离线 · 零云端上传',
    lang_btn: '🌐 Switch to EN',
    drop_title: '将 PDF 论文或图片拖拽到此处，或点击选择文件',
    drop_hint: '支持单篇 PDF 查重、多篇论文跨篇查重以及 PNG / JPG / TIFF 原始实验图，所有文件仅在你的电脑本地处理。',
    opt_wb: '启用 Western Blot 密集条带引擎',
    opt_t1: '仅显示一级高危异常',
    opt_cm: '单图内部复制粘贴检测（实验性）',
    opt_charts: '同时扫描柱状图/折线图',
    opt_vlm: '可选 VLM 语义精排：',
    vlm_off: '关闭（100% 离线纯 CPU）',
    no_files: '尚未选择文件。',
    files_ready: '已就绪 {{n}} 个文件（共 {{mb}} MB）',
    btn_clear: '清空',
    btn_scan: '🔍 开始离线取证扫描',
    btn_open_tab: '📄 新标签页全屏打开 ↗',
    btn_dl_html: '💾 下载 HTML',
    btn_dl_csv: '📊 下载 CSV',
    btn_dl_json: '{{}} 下载 JSON',
    scanning: '正在本地离线扫描 {{n}} 个文件...（已用时 {{s}} 秒）',
    uploading: '正在载入 {{n}} 个本地文件...',
    scan_failed: '扫描出错：',
    rm: '移除',
    kpi_panels: '拆分总子图',
    kpi_t1: '一级高危异常',
    kpi_t2: '二级同图复核',
    kpi_time: '总耗时',
  }}
}};

function tr(k) {{ return (UI_TEXT[LANG] && UI_TEXT[LANG][k]) || UI_TEXT.en[k] || k; }}

function applyLang(lang) {{
  LANG = (lang === 'zh') ? 'zh' : 'en';
  try {{ localStorage.setItem('figsleuth_lang', LANG); }} catch (_) {{}}
  document.getElementById('lang-btn').textContent = tr('lang_btn');
  document.querySelectorAll('[data-i18n]').forEach(el => {{
    const k = el.dataset.i18n;
    if (UI_TEXT[LANG][k] !== undefined) el.textContent = UI_TEXT[LANG][k];
  }});
  renderFiles();
}}

function toggleLang() {{ applyLang(LANG === 'en' ? 'zh' : 'en'); }}

function addFiles(fileList) {{
  for (const f of fileList) {{
    if (!FILES.some(x => x.name === f.name && x.size === f.size)) FILES.push(f);
  }}
  renderFiles();
}}

function removeFile(idx) {{
  FILES.splice(idx, 1);
  renderFiles();
}}

function clearFiles() {{
  FILES.length = 0;
  document.getElementById('file-input').value = '';
  renderFiles();
}}

function renderFiles() {{
  const list = document.getElementById('file-list');
  const scanBtn = document.getElementById('scan-btn');
  const clearBtn = document.getElementById('clear-btn');
  const hint = document.getElementById('file-count-hint');
  list.innerHTML = '';
  if (!FILES.length) {{
    scanBtn.disabled = true;
    clearBtn.style.display = 'none';
    hint.textContent = tr('no_files');
    return;
  }}
  scanBtn.disabled = false;
  clearBtn.style.display = 'inline-flex';
  const totalBytes = FILES.reduce((s, f) => s + f.size, 0);
  hint.textContent = tr('files_ready').replace('{{n}}', FILES.length).replace('{{mb}}', (totalBytes / 1048576).toFixed(2));
  FILES.forEach((f, idx) => {{
    const row = document.createElement('div');
    row.className = 'file-row';
    row.innerHTML = '<div><strong>' + f.name.replace(/</g, '&lt;') + '</strong><span class="file-meta">' + (f.size / 1024).toFixed(1) + ' KB</span></div>';
    const rm = document.createElement('button');
    rm.className = 'rm-btn';
    rm.textContent = tr('rm');
    rm.onclick = () => removeFile(idx);
    row.appendChild(rm);
    list.appendChild(row);
  }});
}}

function fileToBase64(file) {{
  return new Promise((resolve, reject) => {{
    const reader = new FileReader();
    reader.onload = () => {{
      const s = String(reader.result || '');
      const comma = s.indexOf(',');
      resolve(comma >= 0 ? s.slice(comma + 1) : s);
    }};
    reader.onerror = reject;
    reader.readAsDataURL(file);
  }});
}}

async function startScan() {{
  if (!FILES.length) return;
  if (POLL_TIMER) {{ clearInterval(POLL_TIMER); POLL_TIMER = null; }}
  const scanBtn = document.getElementById('scan-btn');
  const statusBox = document.getElementById('status-box');
  const resWrap = document.getElementById('result-wrap');
  scanBtn.disabled = true;
  resWrap.classList.remove('show');
  statusBox.className = 'status-box show';
  statusBox.innerHTML = '<span><span class="spinner"></span>' + tr('uploading').replace('{{n}}', FILES.length) + '</span>';

  try {{
    const encoded = [];
    for (const f of FILES) {{
      encoded.push({{ name: f.name, data_b64: await fileToBase64(f) }});
    }}
    const payload = {{
      files: encoded,
      options: {{
        enable_wb_dense: document.getElementById('opt-wb').checked,
        tier1_only: document.getElementById('opt-t1').checked,
        enable_copy_move: document.getElementById('opt-cm').checked,
        include_charts: document.getElementById('opt-charts').checked,
        vlm_provider: document.getElementById('opt-vlm').value || null,
      }}
    }};
    const resp = await fetch('/api/scan', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify(payload),
    }});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || ('HTTP ' + resp.status));

    const jobId = data.job_id;
    const t0 = Date.now();
    const poll = async () => {{
      const jr = await fetch('/api/jobs/' + jobId);
      const jd = await jr.json();
      const sec = ((Date.now() - t0) / 1000).toFixed(1);
      if (jd.status === 'running') {{
        statusBox.innerHTML = '<span><span class="spinner"></span>' + tr('scanning').replace('{{n}}', FILES.length).replace('{{s}}', sec) + '</span>';
        return;
      }}
      clearInterval(POLL_TIMER);
      POLL_TIMER = null;
      scanBtn.disabled = false;
      if (jd.status === 'error') {{
        statusBox.className = 'status-box show err';
        statusBox.textContent = tr('scan_failed') + (jd.error || 'Unknown error');
        return;
      }}
      statusBox.className = 'status-box';
      showResult(jobId, jd.summary);
    }};
    POLL_TIMER = setInterval(poll, 500);
    await poll();
  }} catch (err) {{
    scanBtn.disabled = false;
    statusBox.className = 'status-box show err';
    statusBox.textContent = tr('scan_failed') + (err.message || err);
  }}
}}

function showResult(jobId, summary) {{
  const resWrap = document.getElementById('result-wrap');
  const kpi = document.getElementById('kpi-strip');
  const htmlUrl = '/api/jobs/' + jobId + '/report.html';
  document.getElementById('btn-open-tab').href = htmlUrl;
  document.getElementById('btn-dl-html').href = htmlUrl + '?download=1';
  document.getElementById('btn-dl-csv').href = '/api/jobs/' + jobId + '/report.csv';
  document.getElementById('btn-dl-json').href = '/api/jobs/' + jobId + '/report.json';
  const t1 = summary.tier1_anomaly_matches ?? 0;
  const t1h = summary.tier1_high_matches ?? 0;
  const t2 = summary.tier2_same_field_matches ?? 0;
  const ms = summary.timing_ms ? Math.round(summary.timing_ms.total) : 0;
  kpi.innerHTML =
    '<span class="kpi-pill">' + tr('kpi_panels') + ': <b>' + summary.panels_segmented + '</b></span>' +
    '<span class="kpi-pill t1">' + tr('kpi_t1') + ': <b>' + t1 + '</b> (HIGH: ' + t1h + ')</span>' +
    '<span class="kpi-pill t2">' + tr('kpi_t2') + ': <b>' + t2 + '</b></span>' +
    '<span class="kpi-pill">' + tr('kpi_time') + ': <b>' + ms + ' ms</b></span>';
  document.getElementById('report-frame').src = htmlUrl;
  resWrap.classList.add('show');
  resWrap.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
}}

const dz = document.getElementById('dropzone');
dz.addEventListener('dragover', (e) => {{ e.preventDefault(); dz.classList.add('dragover'); }});
dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
dz.addEventListener('drop', (e) => {{
  e.preventDefault();
  dz.classList.remove('dragover');
  if (e.dataTransfer && e.dataTransfer.files) addFiles(e.dataTransfer.files);
}});
document.getElementById('file-input').addEventListener('change', (e) => {{
  if (e.target.files) addFiles(e.target.files);
}});

let saved = null;
try {{ saved = localStorage.getItem('figsleuth_lang'); }} catch (_) {{}}
applyLang(saved === 'zh' ? 'zh' : 'en');
</script>
</body>
</html>
"""


def create_webui_server(
    host: str = "127.0.0.1",
    port: int = 8785,
) -> tuple[ThreadingHTTPServer, _JobStore]:
    """Create a local ThreadingHTTPServer bound to (host, port) with an isolated job store."""
    from figsleuth import __version__

    store = _JobStore()
    index_bytes = _render_ui_html(__version__).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path in {"/", "/index.html"}:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(index_bytes)))
                self.end_headers()
                self.wfile.write(index_bytes)
                return

            if path == "/api/health":
                self._send_json(
                    {
                        "status": "ok",
                        "version": __version__,
                        "vlm_configured": {
                            "gemini": bool(
                                os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
                            ),
                            "openai": bool(os.environ.get("OPENAI_API_KEY")),
                            "anthropic": bool(os.environ.get("ANTHROPIC_API_KEY")),
                            "zhipu": bool(
                                os.environ.get("ZHIPU_STANDARD_API_KEY")
                                or os.environ.get("ZHIPU_API_KEY")
                            ),
                        },
                    }
                )
                return

            m_job = re.fullmatch(r"/api/jobs/([a-f0-9]{12})", path)
            if m_job:
                job = store.get_public(m_job.group(1))
                if job is None:
                    self._send_json({"error": "Job not found"}, HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(job)
                return

            m_art = re.fullmatch(r"/api/jobs/([a-f0-9]{12})/report\.(html|csv|json)", path)
            if m_art:
                job_id, kind = m_art.group(1), m_art.group(2)
                art_path = store.get_artifact(job_id, kind)
                if art_path is None:
                    self._send_json({"error": "Report not ready or not found"}, HTTPStatus.NOT_FOUND)
                    return
                content = art_path.read_bytes()
                mime_map = {
                    "html": "text/html; charset=utf-8",
                    "csv": "text/csv; charset=utf-8",
                    "json": "application/json; charset=utf-8",
                }
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime_map[kind])
                self.send_header("Content-Length", str(len(content)))
                if kind in {"csv", "json"} or "download=1" in (parsed.query or ""):
                    self.send_header(
                        "Content-Disposition",
                        f'attachment; filename="figsleuth_report.{kind}"',
                    )
                self.end_headers()
                self.wfile.write(content)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/api/scan":
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json({"error": "Invalid Content-Length"}, HTTPStatus.BAD_REQUEST)
                return
            if length <= 0 or length > MAX_UPLOAD_BYTES:
                self._send_json(
                    {"error": f"Payload size must be between 1 byte and {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."},
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                )
                return

            try:
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                raw_files = body.get("files") or []
                if not isinstance(raw_files, list) or not raw_files:
                    raise ValueError("Please upload at least one PDF or image file.")
                uploaded: list[tuple[str, bytes]] = []
                for item in raw_files:
                    fname = str(item.get("name") or "")
                    b64 = str(item.get("data_b64") or "")
                    if not b64:
                        raise ValueError(f"Empty file payload for '{fname}'")
                    uploaded.append((fname, base64.b64decode(b64)))

                opts = body.get("options") or {}
                vlm_prov = opts.get("vlm_provider") or None
                if vlm_prov not in {None, "gemini", "openai", "anthropic", "zhipu", "ollama"}:
                    raise ValueError(f"Unsupported VLM provider: {vlm_prov}")
                cfg = AuditConfig(
                    enable_wb_dense=bool(opts.get("enable_wb_dense", True)),
                    tier1_only=bool(opts.get("tier1_only", False)),
                    enable_copy_move=bool(opts.get("enable_copy_move", False)),
                    include_charts=bool(opts.get("include_charts", False)),
                    vlm_provider=vlm_prov,
                    min_severity=Severity.MEDIUM,
                )
                job_id = store.create_job(uploaded, cfg)
                self._send_json({"job_id": job_id, "status": "running"}, HTTPStatus.ACCEPTED)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    server = ThreadingHTTPServer((host, port), Handler)
    return server, store


def serve_webui(
    host: str = "127.0.0.1",
    port: int = 8785,
    open_browser: bool = True,
) -> int:
    """Launch the local drag-and-drop FigSleuth Studio Web UI."""
    chosen_port = port
    server = None
    store = None
    for offset in range(10):
        try:
            server, store = create_webui_server(host=host, port=port + offset)
            chosen_port = port + offset
            break
        except OSError:
            continue
    if server is None or store is None:
        raise RuntimeError(f"Could not bind FigSleuth UI to ports {port}..{port + 9}")

    url = f"http://{host}:{chosen_port}"
    print(f"[FigSleuth] Local Drag-and-Drop Studio running at {url}")
    print("[FigSleuth] 100% offline & private — press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[FigSleuth] Shutting down Local Studio...")
    finally:
        server.server_close()
        store.cleanup()
    return 0
