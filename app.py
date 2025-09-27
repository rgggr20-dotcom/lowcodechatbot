import os, json, time, uuid, re
import requests
import streamlit as st
from rapidfuzz import process, fuzz

st.set_page_config(page_title="Lapor Kerusakan Publik", page_icon="🛠️")
st.title("🛠️ Chatbot Lapor Kerusakan (HF Space + Fuzzy)")

# ===== Konfigurasi instansi =====
AGENCY_MAP = {
    "jalan_berlubang":  {"nama": "Dinas Bina Marga / PU",          "kontak": "bina-marga@pemda.go.id"},
    "lampu_jalan_mati": {"nama": "Dinas Perhubungan (PJU)",         "kontak": "dishub@pemda.go.id"},
    "rambu_rusak":      {"nama": "Dinas Perhubungan (Lalu Lintas)", "kontak": "dishub@pemda.go.id"},
    "sampah_menumpuk":  {"nama": "DLH / Dinas Kebersihan",          "kontak": "dlh@pemda.go.id"},
    "tidak_tahu":       {"nama": "Pusat Layanan Publik",            "kontak": "contact-center@pemda.go.id"},
}
CATEGORIES = list(AGENCY_MAP.keys())

# ===== Backend settings =====
SPACE_URL   = st.secrets.get("HF_SPACE_URL", "").strip()  # ex: https://username-space.hf.space
USE_OLLAMA  = (st.secrets.get("USE_OLLAMA", "false").lower() == "true")
OLLAMA_URL  = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL= os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
if "localhost" in OLLAMA_URL or "127.0.0.1" in OLLAMA_URL:
    USE_OLLAMA = False  # Cloud tak bisa call localhost

DEBUG = st.sidebar.toggle("Debug mode", value=False)

SYSTEM = (
    "Kamu adalah asisten pelapor kerusakan publik di Indonesia.\n"
    "Tugas: dari teks laporan singkat, tentukan:\n"
    '- category: salah satu dari ["jalan_berlubang","lampu_jalan_mati","rambu_rusak","sampah_menumpuk","tidak_tahu"]\n'
    "- street: string atau null\n"
    "- city: string atau null\n"
    "- province: string atau null\n"
    "- confidence: angka 0.0..1.0\n"
    "- rationale: 1-2 kalimat ringkas\n"
    "Kembalikan HANYA JSON murni dengan kunci persis di atas. Jika ragu category, gunakan \"tidak_tahu\"."
)

def user_prompt(text: str) -> str:
    return f"Teks: {text}\n\nBalas dalam JSON (tanpa markdown):"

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

def normalize_llm_output(raw: dict) -> dict:
    cat = raw.get("category", raw.get("kategori"))
    stt = raw.get("street",   raw.get("jalan"))
    cty = raw.get("city",     raw.get("kota"))
    prv = raw.get("province", raw.get("provinsi"))
    conf = raw.get("confidence", 0.5)
    try: conf = float(conf)
    except Exception: conf = 0.5
    if cat not in CATEGORIES: cat = "tidak_tahu"
    return {"category":cat, "street":stt or None, "city":cty or None, "province":prv or None,
            "confidence":conf, "rationale": raw.get("rationale","")}

# ===== Util parsing JSON dari teks =====
def _extract_json_block(text: str) -> str | None:
    s = (text or "").strip().strip("`").strip()
    if s.count("{") and s.count("}"):
        s = s[s.find("{"): s.rfind("}")+1]
    m = re.search(r"\{[\s\S]*\}", s)
    return m.group(0) if m else None

# ====== HF SPACE CLIENT (prioritas #1) ======
def call_hf_space(prompt: str) -> str | None:
    if not SPACE_URL: return None
    body = {
        "inputs": f"[SYSTEM]\n{SYSTEM}\n\n[USER]\n{prompt}\n\n[ASSISTANT]\n",
        "parameters": {"max_new_tokens": 320, "temperature": 0.15}
    }
    try:
        # 1) TGI /generate (umum di Space TGI)
        url = SPACE_URL.rstrip("/") + "/generate"
        r = requests.post(url, json=body, timeout=90)
        if r.status_code == 404:
            # 2) OpenAI-like chat route (beberapa Space pakai ini)
            url2 = SPACE_URL.rstrip("/") + "/v1/chat/completions"
            alt = {
                "model": "space-model",
                "messages": [{"role":"system","content":SYSTEM},{"role":"user","content":prompt}],
                "temperature": 0.15, "max_tokens": 320
            }
            r2 = requests.post(url2, json=alt, timeout=90)
            if r2.ok:
                data = r2.json()
                return data["choices"][0]["message"]["content"].strip()
            # 3) Gradio simple: kirim ke root
            r3 = requests.post(SPACE_URL, json={"data":[body["inputs"]]}, timeout=90)
            if r3.ok:
                data = r3.json()
                if isinstance(data, dict):
                    # gradio format: {"data": ["..."]}
                    out = data.get("data", [""])[0]
                    return str(out).strip()
            return None

        r.raise_for_status()
        data = r.json()
        # TGI variasi output
        if isinstance(data, dict):
            out = data.get("generated_text") or data.get("text")
            if out: return out.strip()
        if isinstance(data, list) and data and isinstance(data[0], dict):
            out = data[0].get("generated_text") or data[0].get("text")
            if out: return out.strip()
        # fallback ke raw
        return r.text.strip()
    except Exception as e:
        if DEBUG: st.sidebar.write({"hf_space_error": str(e)})
        return None

# ====== OLLAMA (opsional) ======
def call_ollama(model: str, prompt: str) -> str | None:
    try:
        r = requests.post(f"{OLLAMA_URL}/api/generate", json={
            "model": model,
            "prompt": f"[SYSTEM]\n{SYSTEM}\n\n[USER]\n{prompt}\n\n[ASSISTANT]\n",
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 4096}
        }, timeout=60)
        r.raise_for_status()
        return r.json().get("response","").strip()
    except Exception as e:
        if DEBUG: st.sidebar.write({"ollama_error": str(e)})
        return None

def detect_category_rule(text: str) -> tuple[str,float]:
    t = text.lower()
    score = {"jalan_berlubang":0, "lampu_jalan_mati":0, "rambu_rusak":0, "sampah_menumpuk":0}
    for kw in ["jalan berlubang","aspal bolong","lubang di jalan","aspal terkelupas","bolong","ambles","retak"]:
        if kw in t: score["jalan_berlubang"] += 1
    for kw in ["lampu jalan mati","pju mati","penerangan jalan padam","lampu tidak menyala","gelap","redup"]:
        if kw in t: score["lampu_jalan_mati"] += 1
    for kw in ["rambu rusak","rambu miring","rambu patah","rambu hilang","marka pudar","lampu peringatan mati","rambu tertutup"]:
        if kw in t: score["rambu_rusak"] += 1
    for kw in ["sampah menumpuk","tumpukan sampah","sampah berserakan","tps liar","bau menyengat","kontainer","selokan mampet"]:
        if kw in t: score["sampah_menumpuk"] += 1
    if sum(score.values()) == 0: return "tidak_tahu", 0.45
    cat = max(score, key=score.get)
    conf = 0.55 + 0.1*min(3, score[cat])
    return cat, min(conf, 0.9)

def extract_location_rule(text: str) -> dict:
    """Ekstrak lokasi dari teks tanpa database provinsi/kota"""
    s = " ".join(text.strip().split())
    out = {"street": None, "city": None, "province": None}

    m = re.search(r"\b(jalan|jl\.?|jln\.?|gg|gang)\s+([A-Za-z0-9 .\-]{2,60})", s, flags=re.I)
    if m:
        raw = m.group(2).strip(" ,.;:!?)(")
        out["street"] = (m.group(1).capitalize() + " " + raw.title()).strip()

    # Deteksi kota/kabupaten
    m2 = re.search(r"\b(kota|kabupaten)\s+([A-Za-z .\-]{2,40})", s, flags=re.I)
    if m2:
        out["city"] = f"{m2.group(1).capitalize()} {m2.group(2).strip(' ,.;:!?').title()}"

    # Deteksi provinsi
    m3 = re.search(r"\bprovinsi\s+([A-Za-z .\-]{2,40})", s, flags=re.I)
    if m3:
        out["province"] = m3.group(1).title().strip(" ,.;:!?")

    return out

def fallback_analyze(text: str) -> dict:
    cat, conf = detect_category_rule(text)
    loc = extract_location_rule(text)
    return {"category":cat, "street":loc["street"], "city":loc["city"], "province":loc["province"],
            "confidence":conf, "rationale":"Fallback rule-based + fuzzy."}

# ===== Orkestrasi inferensi =====
def infer_json(text: str) -> dict:
    prompt = user_prompt(text)

    # 0) HF Space (prioritas)
    raw = call_hf_space(prompt)
    if raw:
        jb = _extract_json_block(raw) or raw
        try: return normalize_llm_output(json.loads(jb))
        except:
            if DEBUG: st.sidebar.write({"space_json_error":"parse fail","raw": raw[:400]})

    # 1) Ollama (opsional)
    if USE_OLLAMA:
        raw = call_ollama(OLLAMA_MODEL, prompt)
        if raw:
            jb = _extract_json_block(raw) or raw
            try: return normalize_llm_output(json.loads(jb))
            except:
                if DEBUG: st.sidebar.write({"ollama_json_error":"parse fail","raw": raw[:400]})

    # 2) Fallback deterministic
    if DEBUG: st.sidebar.write({"fallback":"used"})
    return fallback_analyze(text)

# ===== State & UI =====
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

# ===== Debug =====
if DEBUG:
    st.sidebar.markdown("### Diagnostics")
    st.sidebar.write({
        "SPACE_URL": SPACE_URL,
        "USE_OLLAMA": USE_OLLAMA,
        "OLLAMA_URL": OLLAMA_URL,
        "OLLAMA_MODEL": OLLAMA_MODEL,
        "pending": st.session_state.pending
    })
    if st.sidebar.button("Self-test"):
        sample = "Ada jalan berlubang di Jl Melati, Kota Bandung, Jawa Barat"
        out = infer_json(sample)
        st.sidebar.write({"self_test": out})
