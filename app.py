import os, json, time, uuid, re
import requests
import streamlit as st

st.set_page_config(page_title="Lapor Kerusakan Publik", page_icon="🛠️")
st.title("🛠️ Chatbot Lapor Kerusakan (Tahan-404)")

AGENCY_MAP = {
    "jalan_berlubang":  {"nama": "Dinas Bina Marga / PU",          "kontak": "bina-marga@pemda.go.id"},
    "lampu_jalan_mati": {"nama": "Dinas Perhubungan (PJU)",         "kontak": "dishub@pemda.go.id"},
    "rambu_rusak":      {"nama": "Dinas Perhubungan (Lalu Lintas)", "kontak": "dishub@pemda.go.id"},
    "sampah_menumpuk":  {"nama": "DLH / Dinas Kebersihan",          "kontak": "dlh@pemda.go.id"},
    "tidak_tahu":       {"nama": "Pusat Layanan Publik",            "kontak": "contact-center@pemda.go.id"},
}
CATEGORIES = list(AGENCY_MAP.keys())

# ====== Backend config (ubah via Secrets di Cloud) ======
OLLAMA_URL   = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")
USE_OLLAMA   = (st.secrets.get("USE_OLLAMA", "false").lower() == "true")

HF_TOKEN     = st.secrets.get("HF_API_TOKEN", None)
HF_MODEL_ID  = st.secrets.get("HF_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")  # pastikan sudah "Request Access" di HF

# Jika app di Cloud dan OLLAMA_URL localhost → matikan Ollama
if "localhost" in OLLAMA_URL or "127.0.0.1" in OLLAMA_URL:
    USE_OLLAMA = False

DEBUG = st.sidebar.toggle("Debug mode", value=False)

SYSTEM = """Kamu adalah asisten pelapor kerusakan publik di Indonesia.
Tugas: dari teks laporan singkat, tentukan:
- kategori: salah satu dari ["jalan_berlubang","lampu_jalan_mati","rambu_rusak","sampah_menumpuk","tidak_tahu"]
- jalan: nama jalan/gang bila ada (string atau null)
- kota: kota/kabupaten bila ada (string atau null)
- provinsi: provinsi bila ada (string atau null)
- confidence: angka 0.0..1.0 keyakinan kategori
- rationale: ringkas 1-2 kalimat

Kembalikan HANYA JSON murni dengan kunci persis seperti di atas.
Jika ragu kategori, pakai "tidak_tahu".
Jangan menambah teks lain di luar JSON.
"""

def user_prompt(text: str) -> str:
    return f"Teks: {text}\n\nBalas dalam JSON (tanpa markdown):"

# ====== Util umum ======
def ticket_id() -> str:
    return "TCK-" + time.strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6].upper()

def agency_from(cat: str):
    return AGENCY_MAP.get(cat, AGENCY_MAP["tidak_tahu"])

def loc_line(d: dict | None) -> str:
    if not d: return "(lokasi belum terdeteksi)"
    street = d.get("street") or None
    city   = d.get("city") or None
    prov   = d.get("province") or None
    parts=[]
    if street: parts.append(f"Jalan/Gang: {street}")
    if city:   parts.append(f"Kota/Kab: {city}")
    if prov:   parts.append(f"Provinsi: {prov}")
    return " | ".join(parts) if parts else "(lokasi belum terdeteksi)"

def normalize_yesno(s: str) -> str:
    s = (s or "").strip().lower()
    yes = {"y","ya","yes","ok","oke","kirim","send","iya","yup","lanjut"}
    no  = {"n","no","tidak","jangan","batal","cancel","nggak","ga","gak"}
    if s in yes: return "yes"
    if s in no:  return "no"
    return ""

def normalize_llm_output(raw: dict) -> dict:
    cat = raw.get("category", raw.get("kategori"))
    stt = raw.get("street",   raw.get("jalan"))
    cty = raw.get("city",     raw.get("kota"))
    prv = raw.get("province", raw.get("provinsi"))
    conf = raw.get("confidence", 0.5)
    try: conf = float(conf)
    except Exception: conf = 0.5
    if cat not in CATEGORIES:
        cat = "tidak_tahu"
    return {"category":cat, "street":stt or None, "city":cty or None, "province":prv or None,
            "confidence":conf, "rationale": raw.get("rationale","")}

# ====== LLM backends ======
def _extract_json_block(text: str) -> str | None:
    s = (text or "").strip().strip("`").strip()
    if s.count("{") and s.count("}"):
        s = s[s.find("{"): s.rfind("}")+1]
    m = re.search(r"\{[\s\S]*\}", s)
    return m.group(0) if m else None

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

def call_hf_inference(model_id: str, prompt: str) -> str | None:
    if not HF_TOKEN or not model_id: return None
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type":"application/json"}
    payload = {
        "inputs": f"[SYSTEM]\n{SYSTEM}\n\n[USER]\n{prompt}\n\n[ASSISTANT]\n",
        "parameters": {"max_new_tokens": 300, "temperature": 0.2}
    }
    # retry 3x untuk 503 (cold start)
    for attempt in range(3):
        try:
            url = f"https://api-inference.huggingface.co/models/{model_id}?wait_for_model=true"
            r = requests.post(url, headers=headers, json=payload, timeout=60)
            if r.status_code == 404:
                if DEBUG: st.sidebar.write({"hf_status":404, "hint":"Model ID salah / belum Accept access"})
                return None
            if r.status_code == 503:
                j = r.json()
                eta = float(j.get("estimated_time", 3.0))
                if DEBUG: st.sidebar.write({"hf_status":503, "eta":eta, "attempt":attempt+1})
                time.sleep(min(eta, 8.0))
                continue
            r.raise_for_status()
            data = r.json()
            # format umum
            if isinstance(data, list) and data and "generated_text" in data[0]:
                return data[0]["generated_text"].split("[ASSISTANT]")[-1].strip()
            if isinstance(data, dict) and isinstance(data.get("generated_text"), str):
                return data["generated_text"].split("[ASSISTANT]")[-1].strip()
            # fallback ke raw
            jb = _extract_json_block(r.text)
            return (jb or r.text).strip()
        except Exception as e:
            if DEBUG: st.sidebar.write({"hf_error": str(e), "attempt": attempt+1})
            time.sleep(1.0)
    return None

# ====== Fallback deterministic (selalu ada hasil) ======
PROVINCES = [
    "Aceh","Sumatera Utara","Sumatera Barat","Riau","Kepulauan Riau","Jambi","Bengkulu",
    "Sumatera Selatan","Kepulauan Bangka Belitung","Lampung",
    "DKI Jakarta","Jawa Barat","Jawa Tengah","DI Yogyakarta","Jawa Timur","Banten",
    "Bali","Nusa Tenggara Barat","Nusa Tenggara Timur",
    "Kalimantan Barat","Kalimantan Tengah","Kalimantan Selatan","Kalimantan Timur","Kalimantan Utara",
    "Sulawesi Utara","Sulawesi Tengah","Sulawesi Selatan","Sulawesi Tenggara","Gorontalo","Sulawesi Barat",
    "Maluku","Maluku Utara","Papua","Papua Barat","Papua Tengah","Papua Pegunungan","Papua Selatan","Papua Barat Daya"
]

def detect_category_rule(text: str) -> tuple[str,float]:
    t = text.lower()
    score = {"jalan_berlubang":0, "lampu_jalan_mati":0, "rambu_rusak":0, "sampah_menumpuk":0}
    # jalan berlubang
    for kw in ["jalan berlubang","aspal bolong","lubang di jalan","aspal terkelupas","bolong","ambles","retak"]:
        if kw in t: score["jalan_berlubang"] += 1
    # lampu mati
    for kw in ["lampu jalan mati","pju mati","penerangan jalan padam","lampu tidak menyala","gelap","redup"]:
        if kw in t: score["lampu_jalan_mati"] += 1
    # rambu rusak
    for kw in ["rambu rusak","rambu miring","rambu patah","rambu hilang","marka pudar","lampu peringatan mati","rambu tertutup"]:
        if kw in t: score["rambu_rusak"] += 1
    # sampah
    for kw in ["sampah menumpuk","tumpukan sampah","sampah berserakan","tps liar","bau menyengat","kontainer","selokan mampet"]:
        if kw in t: score["sampah_menumpuk"] += 1
    if sum(score.values()) == 0:
        return "tidak_tahu", 0.45
    cat = max(score, key=score.get)
    conf = 0.55 + 0.1*min(3, score[cat])  # 0.55..0.85
    return cat, min(conf, 0.9)

def extract_location_rule(text: str) -> dict:
    s = text.strip()
    out = {"street":None, "city":None, "province":None}

    # street via "jalan|jl|jln|gg|gang <nama>"
    m = re.search(r"\b(jalan|jl\.?|jln\.?|gg|gang)\s+([A-Za-z0-9 .\-]{2,40})", s, flags=re.I)
    if m:
        name = m.group(2).strip(" ,.;:!?)(")
        out["street"] = (m.group(1).capitalize() + " " + name).replace(" ."," ").strip()

    # city: cari pola "kota|kabupaten <nama>"
    m2 = re.search(r"\b(kota|kabupaten)\s+([A-Za-z .\-]{2,40})", s, flags=re.I)
    if m2:
        out["city"] = (m2.group(1).capitalize() + " " + m2.group(2).strip(" ,.;:!?")).strip()
    else:
        # fallback: token kapital setelah "di" atau setelah nama jalan
        m3 = re.search(r"\bdi\s+([A-Z][A-Za-z .\-]{2,40})", s)
        if m3 and len(m3.group(1).split())<=3:
            out["city"] = m3.group(1).strip(" ,.;:!?")

    # province: cocokkan kata kunci provinsi (dengan/ tanpa prefix)
    for p in PROVINCES:
        if re.search(rf"(?i)\b({p}|provinsi\s+{p}|{p}\s+selatan|{p}\s+utara)\b", s):
            out["province"] = p
            break

    return out

def fallback_analyze(text: str) -> dict:
    cat, conf = detect_category_rule(text)
    loc = extract_location_rule(text)
    return {"category":cat, "street":loc["street"], "city":loc["city"], "province":loc["province"],
            "confidence":conf, "rationale":"Hasil fallback rule-based."}

# ====== Orkestrasi inferensi ======
def infer_json(text: str) -> dict:
    prompt = user_prompt(text)

    # 1) Ollama (opsional)
    if USE_OLLAMA:
        raw = call_ollama(OLLAMA_MODEL, prompt)
        if raw:
            jb = _extract_json_block(raw) or raw
            try:
                return normalize_llm_output(json.loads(jb))
            except Exception:
                if DEBUG: st.sidebar.write({"ollama_json_error":"parse fail","raw": raw[:400]})

    # 2) HF Inference
    raw = call_hf_inference(HF_MODEL_ID, prompt)
    if raw:
        jb = _extract_json_block(raw) or raw
        try:
            return normalize_llm_output(json.loads(jb))
        except Exception:
            if DEBUG: st.sidebar.write({"hf_json_error":"parse fail","raw": raw[:400]})

    # 3) Fallback deterministic (selalu ada hasil)
    if DEBUG: st.sidebar.write({"fallback":"used"})
    return fallback_analyze(text)

# ====== STATE ======
if "messages" not in st.session_state: st.session_state.messages = []
if "pending"  not in st.session_state: st.session_state.pending  = None

# render history
for role, content in st.session_state.messages:
    with st.chat_message(role): st.write(content)

# ====== Chat Flow ======
user_text = st.chat_input("Tulis laporan Anda (boleh singkat):")
if user_text:
    st.session_state.messages.append(("user", user_text))
    with st.chat_message("user"): st.write(user_text)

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
            with st.chat_message("assistant"): st.write(sent)
            st.session_state.pending = None
        elif ans == "no":
            st.session_state.pending = None
            st.session_state.messages.append(("assistant","Dibatalkan. Silakan kirim ulang dengan perbaikan."))
            with st.chat_message("assistant"): st.write("Dibatalkan. Silakan kirim ulang dengan perbaikan.")
        else:
            # klarifikasi → gabungkan & inferensi ulang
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
        # permintaan baru
        data = infer_json(user_text)   # <= selalu mengembalikan dict (LLM atau fallback)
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

# ====== Debug panel ======
if DEBUG:
    st.sidebar.markdown("### Diagnostics")
    st.sidebar.write({
        "USE_OLLAMA": USE_OLLAMA,
        "OLLAMA_URL": OLLAMA_URL,
        "OLLAMA_MODEL": OLLAMA_MODEL,
        "HF_MODEL_ID": HF_MODEL_ID,
        "HF_TOKEN?": bool(HF_TOKEN),
        "pending": st.session_state.pending
    })
    if st.sidebar.button("Self-test"):
        sample = "Ada jalan berlubang di Jl Melati, Kota Bandung, Jawa Barat"
        out = infer_json(sample)
        st.sidebar.write({"self_test": out})
