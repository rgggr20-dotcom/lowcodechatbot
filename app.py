import os, json, time, uuid, re
import requests
import streamlit as st

st.set_page_config(page_title="Lapor Kerusakan Publik", page_icon="🛠️")
st.title("🛠️ Chatbot Lapor Kerusakan — LLM (HF Inference API)")

# ========== Konfigurasi ==========
HF_TOKEN = st.secrets.get("HF_API_TOKEN", "").strip()
DEBUG    = st.sidebar.toggle("Debug mode", value=True)

# Daftar model ringan/umum yang biasanya tersedia di Inference API (tanpa gating).
# Urutan = prioritas. App akan memilih yang pertama berhasil.
CANDIDATE_MODELS = [
    "Qwen/Qwen2.5-1.5B-Instruct",
    "microsoft/Phi-3-mini-4k-instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
]

# Kalau mau paksakan model tertentu, isi di secrets: FORCE_MODEL_ID
FORCE_MODEL = st.secrets.get("FORCE_MODEL_ID", "").strip() or None

AGENCY_MAP = {
    "jalan_berlubang":  {"nama": "Dinas Bina Marga / PU",          "kontak": "bina-marga@pemda.go.id"},
    "lampu_jalan_mati": {"nama": "Dinas Perhubungan (PJU)",         "kontak": "dishub@pemda.go.id"},
    "rambu_rusak":      {"nama": "Dinas Perhubungan (Lalu Lintas)", "kontak": "dishub@pemda.go.id"},
    "sampah_menumpuk":  {"nama": "DLH / Dinas Kebersihan",          "kontak": "dlh@pemda.go.id"},
    "tidak_tahu":       {"nama": "Pusat Layanan Publik",            "kontak": "contact-center@pemda.go.id"},
}
CATEGORIES = {"jalan_berlubang","lampu_jalan_mati","rambu_rusak","sampah_menumpuk","tidak_tahu"}

SYSTEM = (
    "Kamu adalah asisten pelapor kerusakan publik di Indonesia.\n"
    "Dari teks laporan singkat, kembalikan HANYA JSON murni dengan kunci persis:\n"
    '{\n'
    '  "category": "jalan_berlubang" | "lampu_jalan_mati" | "rambu_rusak" | "sampah_menumpuk" | "tidak_tahu",\n'
    '  "street": string|null,\n'
    '  "city": string|null,\n'
    '  "province": string|null,\n'
    '  "confidence": float (0.0..1.0),\n'
    '  "rationale": string (1-2 kalimat ringkas)\n'
    '}\n'
    "Jika ragu kategori, gunakan \"tidak_tahu\". Jangan keluarkan teks di luar JSON."
)

# ========== Util UI & Normalisasi ==========
def ticket_id() -> str:
    return "TCK-" + time.strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6].upper()

def agency_from(cat: str):
    return AGENCY_MAP.get(cat, AGENCY_MAP["tidak_tahu"])

def loc_line(d: dict | None) -> str:
    if not d: return "(lokasi belum terdeteksi)"
    parts=[]
    if d.get("street"):   parts.append(f"Jalan/Gang: {d['street']}")
    if d.get("city"):     parts.append(f"Kota/Kab: {d['city']}")
    if d.get("province"): parts.append(f"Provinsi: {d['province']}")
    return " | ".join(parts) if parts else "(lokasi belum terdeteksi)"

def normalize_yesno(s: str) -> str:
    s = (s or "").strip().lower()
    if s in {"y","ya","yes","ok","oke","kirim","send","iya","yup","lanjut"}: return "yes"
    if s in {"n","no","tidak","jangan","batal","cancel","nggak","ga","gak"}:  return "no"
    return ""

def user_prompt(text: str) -> str:
    return f"Teks: {text}\n\nBalas HANYA JSON (tanpa markdown):"

def _extract_json_block(text: str) -> str | None:
    s = (text or "").strip().strip("`").strip()
    if s.count("{") and s.count("}"):
        s = s[s.find("{"): s.rfind("}")+1]
    m = re.search(r"\{[\s\S]*\}", s)
    return m.group(0) if m else None

def _normalize_llm_json(data: dict) -> dict:
    cat = data.get("category", data.get("kategori"))
    stt = data.get("street",   data.get("jalan"))
    cty = data.get("city",     data.get("kota"))
    prv = data.get("province", data.get("provinsi"))
    conf = data.get("confidence", 0.5)
    try: conf = float(conf)
    except: conf = 0.5
    if cat not in CATEGORIES:
        cat = "tidak_tahu"
    for k in ("street","city","province","rationale"):
        if k in data and isinstance(data[k], str) and not data[k].strip():
            data[k] = None if k != "rationale" else ""
    return {"category":cat, "street":stt, "city":cty, "province":prv, "confidence":conf,
            "rationale": data.get("rationale","")}

# ========== HF Inference API ==========
def hf_generate(model_id: str, prompt: str) -> tuple[int, str | None]:
    """Return (status_code, text_or_none)."""
    if not HF_TOKEN:
        return (401, None)
    url = f"https://api-inference.huggingface.co/models/{model_id}"
    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    payload = {
        "inputs": f"[SYSTEM]\n{SYSTEM}\n\n[USER]\n{prompt}\n\n[ASSISTANT]\n",
        "parameters": {
            "max_new_tokens": 320,
            "temperature": 0.15,
            "return_full_text": False
        },
        "options": {"wait_for_model": True}
    }
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=120)
        status = r.status_code
        if status != 200:
            return (status, None)
        data = r.json()
        if isinstance(data, list) and data:
            if "generated_text" in data[0]:
                out = data[0]["generated_text"]
                return (status, out.split("[ASSISTANT]")[-1].strip())
        if isinstance(data, dict) and "generated_text" in data:
            return (status, str(data["generated_text"]).split("[ASSISTANT]")[-1].strip())
        # beberapa model mengembalikan string polos
        if isinstance(data, str):
            return (status, data.strip())
        return (status, None)
    except Exception as e:
        if DEBUG: st.sidebar.write({"hf_exc": str(e), "model": model_id})
        return (599, None)

def pick_working_model() -> str | None:
    """Tes daftar model dan kembalikan yang pertama sukses (HTTP 200 & ada teks)."""
    tests = [FORCE_MODEL] if FORCE_MODEL else CANDIDATE_MODELS
    for mid in tests:
        if not mid: continue
        code, txt = hf_generate(mid, "Balas hanya JSON: {\"ok\": true}")
        if DEBUG: st.sidebar.write({"probe": mid, "status": code, "got_text": bool(txt)})
        if code == 200 and txt:
            return mid
    return None

# ========== Orkestrasi ==========
if "llm_model" not in st.session_state:
    if not HF_TOKEN:
        st.error("Secret HF_API_TOKEN belum diisi. Tambahkan di Settings → Secrets.")
        st.stop()
    chosen = pick_working_model()
    if not chosen:
        st.error("Tidak ada model HF Inference API yang aktif (404/401/503). Coba ganti token atau tunggu sebentar.")
        if DEBUG:
            st.sidebar.write({"candidates": CANDIDATE_MODELS, "forced": FORCE_MODEL})
        st.stop()
    st.session_state.llm_model = chosen

def infer_json(text: str) -> dict | None:
    prompt = user_prompt(text)
    code, raw = hf_generate(st.session_state.llm_model, prompt)
    if DEBUG: st.sidebar.write({"infer_status": code, "model": st.session_state.llm_model})
    if code != 200 or not raw:
        return None
    jb = _extract_json_block(raw) or raw
    try:
        data = json.loads(jb)
    except Exception:
        if DEBUG: st.sidebar.write({"json_parse_error": "parse fail", "raw": raw[:400]})
        return None
    return _normalize_llm_json(data)

# ========== State & UI ==========
if "messages" not in st.session_state: st.session_state.messages = []
if "pending"  not in st.session_state: st.session_state.pending  = None

for role, content in st.session_state.messages:
    with st.chat_message(role): st.write(content)

user_text = st.chat_input("Tulis laporan Anda (boleh singkat):")
if user_text:
    st.session_state.messages.append(("user", user_text))
    with st.chat_message("user"): st.write(user_text)

    if st.session_state.pending:
        ans = normalize_yesno(user_text)
        if ans == "yes":
            p = st.session_state.pending
            tujuan = agency_from(p["category"]); t = ticket_id()
            sent = (
                f"📨 Terkirim!\n"
                f"• Nomor tiket : {t}\n"
                f"• Tujuan      : {tujuan['nama']} ({tujuan['kontak']})\n"
                f"• Ringkasan   : {p['category']} (conf {p['confidence']:.2f}) | {loc_line(p)}"
            )
            st.session_state.messages.append(("assistant", sent))
            with st.chat_message("assistant"): st.write(sent)
            st.session_state.pending = None
        elif ans == "no":
            st.session_state.pending = None
            st.session_state.messages.append(("assistant","Dibatalkan. Silakan kirim ulang dengan perbaikan."))
            with st.chat_message("assistant"): st.write("Dibatalkan. Silakan kirim ulang dengan perbaikan.")
        else:
            merged = (st.session_state.pending.get("_raw_text","") + ". " + user_text).strip()
            data = infer_json(merged)
            if not data:
                msg = "Model belum merespons atau JSON tidak valid. Mohon lengkapi kategori/jalan/kota/provinsi."
                st.session_state.messages.append(("assistant", msg))
                with st.chat_message("assistant"): st.write(msg)
            else:
                st.session_state.pending = {"_raw_text": merged, **data}
                tujuan = agency_from(data["category"])
                reply = (
                    f"Kategori: **{data['category']}** (conf {data['confidence']:.2f})\n"
                    f"Lokasi: {loc_line(data)}\n"
                    f"Instansi: {tujuan['nama']} ({tujuan['kontak']})\n\n"
                    f"Kirim sekarang? (y/n)"
                )
                st.session_state.messages.append(("assistant", reply))
                with st.chat_message("assistant"): st.write(reply)
    else:
        data = infer_json(user_text)
        if not data:
            msg = (
                "Model belum merespons atau JSON tidak valid.\n"
                "• Pastikan HF_API_TOKEN (Read) benar.\n"
                "• Model public & tidak digate.\n"
                "• Coba lagi (server bisa warming-up)."
            )
            st.session_state.messages.append(("assistant", msg))
            with st.chat_message("assistant"): st.write(msg)
        else:
            st.session_state.pending = {"_raw_text": user_text, **data}
            tujuan = agency_from(data["category"])
            reply = (
                f"Kategori: **{data['category']}** (conf {data['confidence']:.2f})\n"
                f"Lokasi: {loc_line(data)}\n"
                f"Instansi: {tujuan['nama']} ({tujuan['kontak']})\n\n"
                f"Kirim sekarang? (y/n)"
            )
            st.session_state.messages.append(("assistant", reply))
            with st.chat_message("assistant"): st.write(reply)

# ========== Diagnostics ==========
if DEBUG:
    st.sidebar.markdown("### Diagnostics")
    st.sidebar.write({
        "HF_TOKEN?": bool(HF_TOKEN),
        "FORCE_MODEL": FORCE_MODEL,
        "CANDIDATES": CANDIDATE_MODELS,
        "ACTIVE_MODEL": st.session_state.get("llm_model"),
        "pending": st.session_state.pending
    })
    if st.sidebar.button("Self-test"):
        sample = "Ada jalan berlubang di Jalan Melati, Kota Bandung, Provinsi Jawa Barat"
        out = infer_json(sample)
        st.sidebar.write({"self_test": out})
