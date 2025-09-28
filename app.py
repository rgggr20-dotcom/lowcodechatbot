import os, json, time, uuid, re, requests
import streamlit as st

st.set_page_config(page_title="Lapor Kerusakan Publik", page_icon="🛠️")
st.title("🛠️ Chatbot Laporan Publik (OpenRouter API)")

# ====== Secrets & Config ======
OPENROUTER_API_KEY = st.secrets.get("OPENROUTER_API_KEY", "").strip()

# Default model pakai slug stabil (tanpa :free)
DEFAULT_MODEL = "meta-llama/llama-3.1-8b-instruct"

# Kandidat fallback (urutkan sesuai preferensi kamu)
FALLBACK_MODELS = [
    "meta-llama/llama-3.1-8b-instruct",
    "qwen/qwen-2.5-7b-instruct",
    "mistralai/mistral-small-2409",
    "openai/gpt-4o-mini",
]

MODEL_ID = st.sidebar.text_input("Model (OpenRouter)", DEFAULT_MODEL).strip() or DEFAULT_MODEL
DEBUG = st.sidebar.toggle("Debug mode", value=False)

# ====== Pemetaan instansi ======
AGENCY_MAP = {
    "jalan_berlubang":  {"nama": "Dinas Bina Marga / PU",          "kontak": "bina-marga@pemda.go.id"},
    "lampu_jalan_mati": {"nama": "Dinas Perhubungan (PJU)",         "kontak": "dishub@pemda.go.id"},
    "rambu_rusak":      {"nama": "Dinas Perhubungan (Lalu Lintas)", "kontak": "dishub@pemda.go.id"},
    "sampah_menumpuk":  {"nama": "DLH / Dinas Kebersihan",          "kontak": "dlh@pemda.go.id"},
    "tidak_tahu":       {"nama": "Pusat Layanan Publik",            "kontak": "contact-center@pemda.go.id"},
}
CAT_SET = set(AGENCY_MAP.keys())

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
    'Jika ragu kategori, gunakan "tidak_tahu". Jangan keluarkan teks di luar JSON.'
)

# ====== Util ======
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
    if s in {"y","ya","yes","ok","oke","kirim","send","iya","lanjut","yup"}: return "yes"
    if s in {"n","no","tidak","jangan","batal","cancel","nggak","ga","gak"}:  return "no"
    return ""

def user_prompt(text: str) -> str:
    return f"Teks: {text}\n\nBalas HANYA JSON (tanpa markdown):"

def _extract_json_block(text: str) -> str | None:
    s = (text or "").strip().strip("`").strip()
    if "{" in s and "}" in s:
        s = s[s.find("{"): s.rfind("}")+1]
    m = re.search(r"\{[\s\S]*\}", s)
    return m.group(0) if m else None

def _normalize_llm_json(data: dict) -> dict:
    cat = data.get("category", data.get("kategori"))
    stt = data.get("street",   data.get("jalan"))
    cty = data.get("city",     data.get("kota"))
    prv = data.get("province", data.get("provinsi"))
    conf = data.get("confidence", 0.5)
    try:
        conf = float(conf)
    except Exception:
        conf = 0.5

    # bersihkan string kosong → None (kecuali rationale)
    def clean_str(x):
        return None if (isinstance(x, str) and not x.strip()) else x

    stt = clean_str(stt)
    cty = clean_str(cty)
    prv = clean_str(prv)
    rat = data.get("rationale", "")
    if not isinstance(rat, str):
        rat = str(rat) if rat is not None else ""

    if cat not in CAT_SET:
        cat = "tidak_tahu"

    return {
        "category": cat,
        "street": stt,
        "city": cty,
        "province": prv,
        "confidence": conf,
        "rationale": rat
    }

# ====== OpenRouter API (dengan fallback & logging) ======
def _post_openrouter(model: str, prompt: str) -> tuple[int, str | None, str | None]:
    if not OPENROUTER_API_KEY:
        return (401, None, "Missing OPENROUTER_API_KEY")

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        # direkomendasikan OpenRouter (optional, tapi baik untuk rate/routing)
        "HTTP-Referer": "https://lapor-kerusakan.example",  # ganti sesuai domain/app kamu
        "X-Title": "Lapor Kerusakan Publik",
    }
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user",   "content": prompt},
        ],
        "temperature": 0.15,
        "max_tokens": 320
    }
    try:
        r = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers=headers, json=body, timeout=90
        )
        txt = None
        try:
            data = r.json()
            txt = (data.get("choices") or [{}])[0].get("message", {}).get("content")
        except Exception:
            pass
        return (r.status_code, txt, r.text if r.text else None)
    except Exception as e:
        return (599, None, str(e))

def call_openrouter(model: str, prompt: str) -> tuple[int, str | None]:
    """
    Coba model yang diminta. Jika 404:
      - jika slug mengandung ':free', coba ulang tanpa ':free'
      - kemudian coba daftar FALLBACK_MODELS
    """
    tried = []

    def _try(m: str):
        code, txt, raw = _post_openrouter(m, prompt)
        if DEBUG:
            st.sidebar.write({"try_model": m, "openrouter_status": code})
            if code != 200:
                st.sidebar.write({"openrouter_raw": (raw or "")[:500]})
        return code, txt

    # 1) model utama
    code, txt = _try(model)
    tried.append(model)
    if code == 200 and txt:
        return code, txt

    # 2) kalau 404 & mengandung ':free' → coba tanpa ':free'
    if code == 404 and ":free" in model:
        m2 = model.split(":")[0]
        if m2 not in tried:
            code, txt = _try(m2)
            tried.append(m2)
            if code == 200 and txt:
                return code, txt

    # 3) fallback list
    for m in FALLBACK_MODELS:
        if m in tried:
            continue
        code, txt = _try(m)
        tried.append(m)
        if code == 200 and txt:
            return code, txt

    # 4) semua gagal
    return code, None

def infer_json(text: str) -> dict | None:
    code, raw = call_openrouter(MODEL_ID, user_prompt(text))
    if DEBUG:
        st.sidebar.write({"final_status": code})
    if code == 401:
        st.error("OPENROUTER_API_KEY tidak ada/tidak valid.")
        return None
    if code != 200 or not raw:
        return None
    jb = _extract_json_block(raw) or raw
    try:
        data = json.loads(jb)
    except Exception:
        if DEBUG:
            st.sidebar.write({"json_parse_error": True, "raw": (raw or "")[:400]})
        return None
    return _normalize_llm_json(data)

# ====== State & UI ======
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending" not in st.session_state:
    st.session_state.pending = None

for role, content in st.session_state.messages:
    with st.chat_message(role):
        st.write(content)

user_text = st.chat_input("Tulis laporan Anda…")
if user_text:
    st.session_state.messages.append(("user", user_text))
    with st.chat_message("user"):
        st.write(user_text)

    if st.session_state.pending:
        ans = normalize_yesno(user_text)
        if ans == "yes":
            p = st.session_state.pending
            tujuan = agency_from(p["category"])
            t = ticket_id()
            sent = (
                f"📨 Terkirim!\n"
                f"• Nomor tiket : {t}\n"
                f"• Tujuan      : {tujuan['nama']} ({tujuan['kontak']})\n"
                f"• Ringkasan   : {p['category']} (conf {p['confidence']:.2f}) | {loc_line(p)}"
            )
            st.session_state.messages.append(("assistant", sent))
            with st.chat_message("assistant"):
                st.write(sent)
            st.session_state.pending = None
        elif ans == "no":
            st.session_state.pending = None
            st.session_state.messages.append(("assistant", "❌ Dibatalkan. Silakan kirim ulang."))
            with st.chat_message("assistant"):
                st.write("❌ Dibatalkan. Silakan kirim ulang.")
        else:
            merged = (st.session_state.pending.get("_raw_text", "") + ". " + user_text).strip()
            data = infer_json(merged)
            if not data:
                msg = "Model belum merespons atau JSON tidak valid. Lengkapi kategori/jalan/kota/provinsi."
                st.session_state.messages.append(("assistant", msg))
                with st.chat_message("assistant"):
                    st.write(msg)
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
                with st.chat_message("assistant"):
                    st.write(reply)
    else:
        data = infer_json(user_text)
        if not data:
            msg = (
                "⚠️ Gagal mengambil hasil dari OpenRouter.\n"
                "- Pastikan OPENROUTER_API_KEY ada di Secrets.\n"
                "- Coba model lain di sidebar (mis. "
                "`meta-llama/llama-3.1-8b-instruct`, `qwen/qwen-2.5-7b-instruct`, "
                "`mistralai/mistral-small-2409`, `openai/gpt-4o-mini`)."
            )
            st.session_state.messages.append(("assistant", msg))
            with st.chat_message("assistant"):
                st.write(msg)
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
            with st.chat_message("assistant"):
                st.write(reply)

# ====== Diagnostics ======
if DEBUG:
    st.sidebar.markdown("### Diagnostics")
    st.sidebar.write({
        "MODEL_ID": MODEL_ID,
        "OPENROUTER_KEY?": bool(OPENROUTER_API_KEY),
        "pending": st.session_state.pending
    })
    if st.sidebar.button("Self-test"):
        sample = "Ada jalan berlubang di Jalan Melati, Kota Bandung, Jawa Barat"
        st.sidebar.write({"self_test": infer_json(sample)})
