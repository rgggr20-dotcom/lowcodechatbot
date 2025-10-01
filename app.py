import os, json, time, uuid, re, requests
import streamlit as st

st.set_page_config(page_title="Lapor Kerusakan Publik", page_icon="🛠️")
st.title("🛠️ Chatbot Laporan Publik")

OPENROUTER_API_KEY = st.secrets.get("OPENROUTER_API_KEY", "").strip()

DEFAULT_MODEL = "meta-llama/llama-3.1-8b-instruct"


MODEL_ID = st.sidebar.text_input("Model (OpenRouter)", DEFAULT_MODEL).strip() or DEFAULT_MODEL
DEBUG = st.sidebar.toggle("Debug mode", value=False)
UNKNOWN_THRESHOLD = st.sidebar.slider("Ambang 'tidak_tahu'", 0.30, 0.90, 0.55, 0.01)

# ====== Pemetaan instansi ======
AGENCY_MAP = {
    # Jalan & penerangan jalan
    "jalan_berlubang":            {"nama": "Dinas Bina Marga / PU",              "kontak": "bina-marga@pemda.go.id"},
    "lampu_jalan_mati":           {"nama": "Dinas Perhubungan (PJU)",             "kontak": "pju@pemda.go.id"},

    # Lalu lintas & keselamatan jalan
    "lampu_lalu_lintas_mati":     {"nama": "Dinas Perhubungan (Lalu Lintas)",     "kontak": "dishub.lalin@pemda.go.id"},
    "rambu_rusak":                {"nama": "Dinas Perhubungan (Lalu Lintas)",     "kontak": "dishub.lalin@pemda.go.id"},
    "marka_jalan_pudar":          {"nama": "Dinas Perhubungan (Lalu Lintas)",     "kontak": "dishub.lalin@pemda.go.id"},
    "trotoar_rusak":              {"nama": "Dinas Bina Marga / PU",               "kontak": "bina-marga@pemda.go.id"},

    # Drainase / air hujan
    "selokan_mampet":             {"nama": "Dinas PU (Drainase)",                 "kontak": "drainase@pemda.go.id"},
    "banjir_lokal":               {"nama": "Dinas PU (Drainase) / BPBD",          "kontak": "bpbd@pemda.go.id"},

    # Lingkungan
    "sampah_menumpuk":            {"nama": "DLH / Dinas Kebersihan",              "kontak": "dlh@pemda.go.id"},
    "pembuangan_sampah_ilegal":   {"nama": "DLH / Dinas Kebersihan",              "kontak": "dlh@pemda.go.id"},

    # Pertamanan / darurat ringan
    "pohon_tumbang":              {"nama": "Dinas Pertamanan / BPBD",             "kontak": "pertamanan@pemda.go.id"},

    # Utilitas (biasanya BUMD/BUMN – diteruskan via pusat layanan)
    "kebocoran_pipa_air":         {"nama": "PDAM / Perumda Air Minum",            "kontak": "pdam@pemda.go.id"},
    "kabel_listrik_berbahaya":    {"nama": "PLN / Pusat Layanan Darurat",         "kontak": "pln@pemda.go.id"},

    # fallback
    "tidak_tahu":                 {"nama": "Pusat Layanan Publik",                "kontak": "contact-center@pemda.go.id"},
}
CAT_SET = set(AGENCY_MAP.keys())

# Susun daftar kategori untuk prompt SYSTEM agar konsisten
_ALLOWED_CATS = " | ".join([
    '"jalan_berlubang"',
    '"lampu_jalan_mati"',
    '"lampu_lalu_lintas_mati"',
    '"rambu_rusak"',
    '"marka_jalan_pudar"',
    '"trotoar_rusak"',
    '"selokan_mampet"',
    '"banjir_lokal"',
    '"pohon_tumbang"',
    '"sampah_menumpuk"',
    '"pembuangan_sampah_ilegal"',
    '"kebocoran_pipa_air"',
    '"kabel_listrik_berbahaya"',
    '"tidak_tahu"',
])

SYSTEM = (
    "Kamu adalah asisten pelapor kerusakan publik di Indonesia.\n"
    "Dari teks laporan singkat, kembalikan HANYA JSON murni dengan kunci persis:\n"
    "{\n"
    f'  "category": {_ALLOWED_CATS},\n'
    '  "street": string|null,\n'
    '  "city": string|null,\n'
    '  "province": string|null,\n'
    '  "confidence": float (0.0..1.0),\n'
    '  "rationale": string (1-2 kalimat ringkas)\n'
    "}\n"
    'Jika ragu kategori, gunakan "tidak_tahu". Jangan keluarkan teks di luar JSON.'
)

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
    if s in {"y","ya","yes","ok","oke","kirim","send","iya","yup"}: return "yes"
    if s in {"n","no","tidak","jangan","batal","cancel","nggak","gak"}:  return "no"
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

    # bersihkan string kosong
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
    
def apply_unknown_threshold(data: dict, thr: float) -> dict:
    # data: {"category","street","city","province","confidence","rationale"}
    out = dict(data)
    conf = float(out.get("confidence", 0.0) or 0.0)
    cat  = out.get("category", "tidak_tahu")
    if cat != "tidak_tahu" and conf < thr:
        out["category"] = "tidak_tahu"
    return out

# ====== OpenRouter ======
def _post_openrouter(model: str, prompt: str) -> tuple[int, str | None, str | None]:
    if not OPENROUTER_API_KEY:
        return (401, None, "Missing OPENROUTER_API_KEY")

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://lapor-kerusakan.example",  # ganti sesuai domain/app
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

    # 2) jika gagal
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
            if data:
                data = apply_unknown_threshold(data, UNKNOWN_THRESHOLD)
            if not data:
                msg = "Model belum merespons atau input tidak valid. Lengkapi kategori/jalan/kota/provinsi."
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
        if data:
            data = apply_unknown_threshold(data, UNKNOWN_THRESHOLD)
        if not data:
            msg = (
                "Gagal mengambil hasil dari OpenRouter.\n"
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

#debug untuk cek masalah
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
