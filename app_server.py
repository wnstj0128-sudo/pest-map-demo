import csv
import gzip
import json
import math
import os
import re
import time
import threading
from datetime import datetime, timedelta
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen

import numpy as np
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
REPORTS_PATH = BASE_DIR / "user_reports.json"
PUBLIC_CONFIG_PATH = BASE_DIR / "public_data_config.local.json"
AGENT_CONFIG_PATH = BASE_DIR / "api_agent_config.local.json"
WEATHER_DATA_JSON_PATH = BASE_DIR / "weather_data.local.json"
WEATHER_DATA_CSV_PATH = BASE_DIR / "weather_data.local.csv"
SOCIAL_DATA_JSON_PATH = BASE_DIR / "social_data.local.json"
SOCIAL_DATA_CSV_PATH = BASE_DIR / "social_data.local.csv"
KNOWLEDGE_PATH = BASE_DIR / "pest_knowledge_base.json"
MODEL_METRICS_PATH = MODEL_DIR / "model_metrics.json"
HOST = os.environ.get("PEST_MAP_HOST", "127.0.0.1")
PORT = int(os.environ.get("PEST_MAP_PORT", "8877"))
MAX_BODY_BYTES = 16 * 1024
MAX_REPORT_TEXT_LENGTH = 500
JSON_GZIP_MIN_BYTES = 1024

PEST_LABELS = {
    "bedbug": "빈대",
    "cockroach": "바퀴벌레",
    "lovebug": "러브버그",
    "mosquito": "모기",
    "none": "해충 아님",
    "tick": "진드기",
    "wasp": "말벌",
}

KOREAN_PARTICLES = [
    "으로부터", "로부터", "에서", "에게", "한테", "께서", "처럼", "보다",
    "까지", "부터", "으로", "라고", "이라고", "이나마", "이나", "은",
    "는", "이", "가", "을", "를", "에", "의", "도", "만", "로",
    "와", "과", "나",
]

PEST_KEYWORDS = {
    "wasp": ["장수말벌", "말벌", "벌집", "wasp", "hornet", "bee hive"],
    "tick": ["진드기", "tick", "ticks", "mite"],
    "mosquito": ["모기", "mosquito", "mosquitoes", "mossquito"],
    "bedbug": ["베드버그", "빈대", "bedbug", "bed bug", "bedbugs"],
    "lovebug": ["러브버그", "러브 버그", "러브 벌레", "lovebug", "love bug"],
    "cockroach": ["바퀴벌레", "바퀴벌래", "바퀴 벌레", "cockroach", "cockroaches", "roach", "roaches"],
}

CANONICAL_TERMS = {
    "wasp": "말벌",
    "tick": "진드기",
    "mosquito": "모기",
    "bedbug": "빈대",
    "lovebug": "러브버그",
    "cockroach": "바퀴벌레",
}

TEXT_REPLACEMENTS = {
    "바퀴벌래": "바퀴벌레",
    "바퀴 벌레": "바퀴벌레",
    "러브 버그": "러브버그",
    "러브벌레": "러브버그",
    "베드 버그": "베드버그",
    "bed bug": "bedbug",
    "love bug": "lovebug",
}

LOCATION_COORDS = {
    "수원역": [37.2663, 127.0002],
    "홍대입구역": [37.5572, 126.9245],
    "천안아산역": [36.7946, 127.1044],
    "천안": [36.8151, 127.1139],
    "아산": [36.7898, 127.0018],
    "여의도공원": [37.5266, 126.9228],
    "잠실역": [37.5133, 127.1000],
    "강남역": [37.4979, 127.0276],
    "서울숲": [37.5446, 127.0374],
    "광화문": [37.5759, 126.9768],
    "은평구 불광천": [37.6049, 126.9186],
    "불광천": [37.5890, 126.9137],
    "부산 해운대": [35.1631, 129.1635],
    "인천 송도": [37.3894, 126.6458],
    "대전역": [36.3325, 127.4349],
}

PUBLIC_DATA_STATUS = {
    "configured": False,
    "enabled": False,
    "keyword": "해충",
    "fetched": 0,
    "active": 0,
    "filteredResolved": 0,
    "error": "public_data_config.local.json 없음",
    "lastCheckedAt": None,
}

AGENT_CACHE = {"expires_at": 0, "payload": None}
AGENT_CACHE_SECONDS = 900
AGENT_LOCK = threading.Lock()
REPORTS_LOCK = threading.Lock()
PUBLIC_DATA_CACHE = {"expires_at": 0, "reports": [], "status": None}
PUBLIC_DATA_CACHE_SECONDS = 300

AGENT_STATUS = {
    "configured": False,
    "enabled": False,
    "naverSearch": "disabled",
    "naverDatalab": "disabled",
    "kmaWeather": "disabled",
    "weatherData": "disabled",
    "error": "api_agent_config.local.json 없음",
    "lastCheckedAt": None,
}

AGENT_PEST_WORDS = {
    "mosquito": "모기",
    "tick": "진드기",
    "bedbug": "빈대",
    "lovebug": "러브버그",
    "wasp": "말벌",
    "cockroach": "바퀴벌레",
}

AGENT_DEFAULT_LOCATIONS = ["천안", "수원역", "강남역", "서울숲", "광화문"]


def load_knowledge_base():
    return read_json(KNOWLEDGE_PATH, {})


def normalize_user_text(text):
    normalized = str(text or "").lower()
    normalized = re.sub(r"\s+", " ", normalized).strip()
    for source, target in TEXT_REPLACEMENTS.items():
        normalized = normalized.replace(source, target)
    for label, keywords in PEST_KEYWORDS.items():
        canonical = CANONICAL_TERMS.get(label, label)
        for keyword in sorted(keywords, key=len, reverse=True):
            normalized = re.sub(re.escape(keyword.lower()), f" {canonical} ", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def strip_korean_particles(text):
    cleaned_tokens = []
    for raw_token in normalize_user_text(text).split():
        token = raw_token.strip(".,!?;:()[]{}\"'")
        changed = True
        while changed:
            changed = False
            for particle in KOREAN_PARTICLES:
                if len(token) > len(particle) + 1 and token.endswith(particle):
                    token = token[: -len(particle)]
                    changed = True
                    break
        if token:
            cleaned_tokens.append(token)
    return " ".join(cleaned_tokens)


class PestModel:
    def __init__(self):
        vocab = json.loads((MODEL_DIR / "vocab.json").read_text(encoding="utf-8"))
        self.label_map = json.loads((MODEL_DIR / "label_map.json").read_text(encoding="utf-8"))
        self.labels = [self.label_map[str(i)] for i in range(len(self.label_map))]
        self.vectorizer = tf.keras.layers.TextVectorization(
            max_tokens=2000,
            output_mode="int",
            output_sequence_length=32,
            standardize="lower_and_strip_punctuation",
        )
        self.vectorizer.set_vocabulary(vocab)
        self.interpreter = tf.lite.Interpreter(model_content=(MODEL_DIR / "pest_model.tflite").read_bytes())
        self.interpreter.allocate_tensors()
        self.input_detail = self.interpreter.get_input_details()[0]
        self.output_detail = self.interpreter.get_output_details()[0]
        self.lock = threading.Lock()

    def predict(self, text):
        model_text = strip_korean_particles(text)
        x = self.vectorizer([model_text]).numpy().astype("int32")
        with self.lock:
            self.interpreter.set_tensor(self.input_detail["index"], x)
            self.interpreter.invoke()
            probs = self.interpreter.get_tensor(self.output_detail["index"])[0].copy()
        order = np.argsort(probs)[::-1]
        return [
            {
                "label": self.labels[int(i)],
                "name": PEST_LABELS.get(self.labels[int(i)], self.labels[int(i)]),
                "probability": float(probs[int(i)]),
            }
            for i in order
        ]


MODEL = PestModel()


def read_json(path, fallback):
    if not path.exists():
        return fallback
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        return fallback


def write_json(path, data):
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def http_json(url, headers=None, timeout=8):
    request = Request(url, headers=headers or {})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def update_agent_status(**kwargs):
    AGENT_STATUS.update(kwargs)
    AGENT_STATUS["lastCheckedAt"] = int(time.time())


def strip_html(value):
    return re.sub(r"<[^>]+>", "", str(value or ""))


def kma_base_datetime(now=None):
    now = now or datetime.now()
    slots = ["0200", "0500", "0800", "1100", "1400", "1700", "2000", "2300"]
    current = now.strftime("%H%M")
    base_time = None
    for slot in slots:
        if current >= slot:
            base_time = slot
    if base_time is None:
        base_day = now - timedelta(days=1)
        base_time = "2300"
    else:
        base_day = now
    return base_day.strftime("%Y%m%d"), base_time


def latlon_to_kma_grid(lat, lon):
    # KMA DFS grid conversion. Keeps weather API config light: app can store lat/lng only.
    import math

    re_km = 6371.00877 / 5.0
    grid = 5.0
    slat1 = math.radians(30.0)
    slat2 = math.radians(60.0)
    olon = math.radians(126.0)
    olat = math.radians(38.0)
    xo = 43
    yo = 136
    sn = math.tan(math.pi * 0.25 + slat2 * 0.5) / math.tan(math.pi * 0.25 + slat1 * 0.5)
    sn = math.log(math.cos(slat1) / math.cos(slat2)) / math.log(sn)
    sf = math.tan(math.pi * 0.25 + slat1 * 0.5)
    sf = (sf ** sn) * math.cos(slat1) / sn
    ro = math.tan(math.pi * 0.25 + olat * 0.5)
    ro = re_km * sf / (ro ** sn)
    ra = math.tan(math.pi * 0.25 + math.radians(lat) * 0.5)
    ra = re_km * sf / (ra ** sn)
    theta = math.radians(lon) - olon
    if theta > math.pi:
        theta -= 2.0 * math.pi
    if theta < -math.pi:
        theta += 2.0 * math.pi
    theta *= sn
    return int(ra * math.sin(theta) + xo + 0.5), int(ro - ra * math.cos(theta) + yo + 0.5)


def naver_headers(config):
    return {
        "X-Naver-Client-Id": config.get("clientId", ""),
        "X-Naver-Client-Secret": config.get("clientSecret", ""),
    }


def fetch_naver_search_signal(config, location, pest_word):
    query = f"{location} {pest_word}"
    services = config.get("searchServices") or ["news", "blog", "webkr"]
    total = 0
    examples = []
    errors = []
    for service in services:
        params = urlencode({"query": query, "display": 3, "sort": "date"})
        url = f"https://openapi.naver.com/v1/search/{service}.json?{params}"
        try:
            payload = http_json(url, headers=naver_headers(config))
        except Exception as exc:
            errors.append(str(exc))
            continue
        items = payload.get("items", [])
        total += int(payload.get("total", 0))
        for item in items[:3]:
            examples.append(
                {
                    "source": service,
                    "title": strip_html(item.get("title", "")),
                    "link": item.get("link"),
                    "date": item.get("pubDate") or item.get("postdate"),
                }
            )

    text = " ".join(item["title"] for item in examples)
    matches = text.count(pest_word) + text.count(location)
    score = min(30, int(total // 10) + matches * 3)
    error = "; ".join(sorted(set(errors))) if errors and not total else None
    return {
        "query": query,
        "total": total,
        "recentCount": len(examples),
        "score": score,
        "examples": examples[:5],
        "error": error,
    }


def fetch_naver_datalab_signal(config, pest_words):
    end = datetime.now().date()
    start = end - timedelta(days=30)
    trend = {}
    for offset in range(0, len(pest_words), 5):
        group = pest_words[offset : offset + 5]
        body = json.dumps(
            {
                "startDate": start.isoformat(),
                "endDate": end.isoformat(),
                "timeUnit": "date",
                "keywordGroups": [{"groupName": word, "keywords": [word, f"{word} 신고"]} for word in group],
            },
            ensure_ascii=False,
        ).encode("utf-8")
        request = Request(
            "https://openapi.naver.com/v1/datalab/search",
            data=body,
            headers={**naver_headers(config), "Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=8) as response:
            payload = json.loads(response.read().decode("utf-8"))
        for result in payload.get("results", []):
            points = result.get("data", [])
            recent = sum(float(point.get("ratio", 0)) for point in points[-7:])
            previous = sum(float(point.get("ratio", 0)) for point in points[-14:-7]) or 1.0
            trend[result.get("title")] = {
                "recent7": recent,
                "previous7": previous,
                "growth": round((recent - previous) / previous, 3),
                "score": max(0, min(25, int((recent / 7.0) * 0.25 + max(0, recent - previous) * 0.05))),
            }
    return trend


def parse_float(value, default=0):
    try:
        return float(str(value).replace("mm", "").replace("%", "").replace("강수없음", "0").strip())
    except (TypeError, ValueError):
        return default


def valid_coords(coords):
    if not isinstance(coords, list) or len(coords) != 2:
        return False
    try:
        lat = float(coords[0])
        lng = float(coords[1])
    except (TypeError, ValueError):
        return False
    return math.isfinite(lat) and math.isfinite(lng) and -90 <= lat <= 90 and -180 <= lng <= 180


def normalize_coords(coords):
    return [float(coords[0]), float(coords[1])] if valid_coords(coords) else None


def clean_text(value, max_length=MAX_REPORT_TEXT_LENGTH):
    return str(value or "").strip()[:max_length]


def load_weather_rows():
    if WEATHER_DATA_JSON_PATH.exists():
        data = read_json(WEATHER_DATA_JSON_PATH, [])
        return data if isinstance(data, list) else data.get("data", [])
    if WEATHER_DATA_CSV_PATH.exists():
        with WEATHER_DATA_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))
    return []


def fetch_local_weather_signal(location):
    rows = load_weather_rows()
    selected = None
    normalized_location = strip_korean_particles(location)
    for row in rows:
        row_location = str(row.get("location") or row.get("place") or row.get("name") or "")
        if row_location == location or row_location in normalized_location or normalized_location in row_location:
            selected = row
            break
    if not selected:
        return {"score": 0, "source": "local", "reason": "기상 데이터 없음"}

    temp = parse_float(selected.get("temp") or selected.get("temperature") or selected.get("TMP"))
    humidity = parse_float(selected.get("humidity") or selected.get("REH"))
    rain = parse_float(selected.get("rain") or selected.get("precipitation") or selected.get("PCP"))
    score = 0
    if temp >= 22:
        score += 12
    if humidity >= 65:
        score += 10
    if rain > 0:
        score += 8
    return {"score": score, "source": "local", "temp": temp, "humidity": humidity, "rain": rain}


def knowledge_signal(label, location, weather):
    knowledge = load_knowledge_base().get(label, {})
    rules = knowledge.get("weatherRules", {})
    reasons = []
    score = 0
    month = datetime.now().month

    if month in knowledge.get("seasonMonths", []):
        score += 8
        reasons.append(f"{month}월은 {knowledge.get('name', label)} 관찰 가능 시기입니다.")

    temp = parse_float(weather.get("temp"))
    humidity = parse_float(weather.get("humidity"))
    rain = parse_float(weather.get("rain"))
    if rules.get("tempMin") and temp >= rules["tempMin"]:
        score += 6
        reasons.append(f"기온 {temp:g}도가 기준({rules['tempMin']}도) 이상입니다.")
    if rules.get("humidityMin") and humidity >= rules["humidityMin"]:
        score += 6
        reasons.append(f"습도 {humidity:g}%가 기준({rules['humidityMin']}%) 이상입니다.")
    if rules.get("rainBoost") and rain > 0:
        score += 5
        reasons.append("강수 신호가 있어 번식/출현 조건이 강화됩니다.")

    for keyword in knowledge.get("placeKeywords", []):
        if keyword and keyword in location:
            score += 5
            reasons.append(f"장소명에 '{keyword}' 특성이 포함됩니다.")
            break

    if not reasons:
        reasons.extend(knowledge.get("reasons", [])[:1])

    return {
        "score": min(score, 25),
        "reasons": reasons[:4],
        "sources": knowledge.get("sources", []),
    }


def build_evidence(location, pest_word, search, trend, weather, model_result, knowledge, forecast_score):
    evidence = []
    if search.get("total"):
        evidence.append(
            {
                "type": "news",
                "title": f"네이버 검색 {search.get('total')}건",
                "detail": f"최근 검색어: {location} {pest_word}",
                "items": search.get("examples", [])[:3],
            }
        )
    elif search.get("error"):
        evidence.append({"type": "news", "title": "뉴스/블로그 검색 비활성", "detail": search.get("error")})

    if trend:
        growth = float(trend.get("growth", 0) or 0)
        evidence.append(
            {
                "type": "trend",
                "title": "네이버 데이터랩 검색 추세",
                "detail": f"최근 7일/이전 7일 변화율 {growth:.2f}",
            }
        )

    if weather.get("source"):
        evidence.append(
            {
                "type": "weather",
                "title": "기상자료",
                "detail": f"기온 {weather.get('temp', 0):g}도, 습도 {weather.get('humidity', 0):g}%, 강수 {weather.get('rain', 0):g}mm",
            }
        )

    top = model_result.get("topPrediction", {})
    evidence.append(
        {
            "type": "model",
            "title": "문장 분류 모델",
            "detail": f"{top.get('name', top.get('label'))} {round(float(top.get('probability', 0)) * 100)}%",
        }
    )

    for reason in knowledge.get("reasons", [])[:3]:
        evidence.append({"type": "knowledge", "title": "해충 발생 조건", "detail": reason})

    level = "높음" if forecast_score >= 70 else "주의" if forecast_score >= 45 else "관찰"
    return evidence, {"horizonDays": 7, "score": forecast_score, "level": level}


def load_social_rows():
    if SOCIAL_DATA_JSON_PATH.exists():
        data = read_json(SOCIAL_DATA_JSON_PATH, [])
        return data if isinstance(data, list) else data.get("data", [])
    if SOCIAL_DATA_CSV_PATH.exists():
        with SOCIAL_DATA_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))
    return []


def load_social_reports():
    reports = []
    for index, row in enumerate(load_social_rows()):
        text = str(row.get("text") or row.get("content") or "")
        if not text:
            continue
        if str(row.get("status", "")).lower() in {"resolved", "closed", "done", "해결", "완료"}:
            continue
        prediction = predict_payload(text)
        label = row.get("pest_label") or prediction["topPrediction"]["label"]
        if label == "none":
            continue
        location = row.get("location") or prediction["verification"]["location"]
        lat = row.get("lat") or row.get("latitude")
        lng = row.get("lng") or row.get("lon") or row.get("longitude")
        coords = [parse_float(lat), parse_float(lng)] if lat and lng else LOCATION_COORDS.get(location)
        reports.append(
            {
                "id": f"social-{index}",
                "source": row.get("source") or "social",
                "text": text[:240],
                "location": location,
                "pest_label": label,
                "pest_name": PEST_LABELS.get(label, label),
                "confidence": parse_float(row.get("confidence"), prediction["topPrediction"]["probability"]),
                "status": "active",
                "created_at": int(time.time()) - index,
                "coords": coords,
                "url": row.get("url") or row.get("link"),
                "evidence": [{"type": "external", "title": row.get("source") or "SNS/뉴스", "detail": text[:120]}],
            }
        )
    return reports


def validate_model_examples():
    examples = [
        "천안에 말벌이 있습니다.",
        "수원역에 바퀴벌레가 많습니다.",
        "강남역 근처에 모기가 많습니다.",
        "서울숲에서 러브버그를 봤습니다.",
        "광화문에 빈대 신고가 있습니다.",
        "날씨가 좋고 산책하기 좋습니다.",
        "코엑스지하에서바퀴벌래봤어요",
        "cockroach at coex basement",
        "mosquito near gangnam station",
        "bed bug found in hotel",
        "love bug swarm near park",
        "hornet nest around building",
    ]
    expected = [
        "wasp",
        "cockroach",
        "mosquito",
        "lovebug",
        "bedbug",
        "none",
        "cockroach",
        "cockroach",
        "mosquito",
        "bedbug",
        "lovebug",
        "wasp",
    ]
    rows = []
    correct = 0
    for text, label in zip(examples, expected):
        prediction = predict_payload(text)
        top = prediction["topPrediction"]["label"]
        ok = top == label
        correct += int(ok)
        rows.append(
            {
                "text": text,
                "expected": label,
                "predicted": top,
                "probability": prediction["topPrediction"]["probability"],
                "ok": ok,
                "normalizedText": prediction["normalizedText"],
                "correctedText": prediction["inputAnalysis"]["correctedText"],
                "handledInput": prediction["inputAnalysis"]["handledTyposSpacingEnglish"],
            }
        )
    return {
        "accuracy": correct / len(rows),
        "correct": correct,
        "total": len(rows),
        "examples": rows,
        "trainingMetrics": read_json(MODEL_METRICS_PATH, {}),
        "algorithm": {
            "model": "TensorFlow Lite text classifier",
            "preprocessing": "조사 제거, 오타/띄어쓰기/영어 해충명 보정",
            "postprocessing": "키워드 사전 확률 보정, 장소 표현 검증",
        },
        "note": "오타, 띄어쓰기 누락, 영어 해충명 입력을 포함한 기능 진단 세트입니다.",
    }


def file_mtime(path):
    return path.stat().st_mtime if path.exists() else 0


def agent_cache_key():
    return (
        file_mtime(AGENT_CONFIG_PATH),
        file_mtime(WEATHER_DATA_JSON_PATH),
        file_mtime(WEATHER_DATA_CSV_PATH),
        file_mtime(KNOWLEDGE_PATH),
    )


def run_pest_agent(force=False):
    now = int(time.time())
    cache_key = agent_cache_key()
    with AGENT_LOCK:
        if (
            not force
            and AGENT_CACHE["payload"]
            and AGENT_CACHE["expires_at"] > now
            and AGENT_CACHE.get("key") == cache_key
        ):
            return AGENT_CACHE["payload"]

    if not AGENT_CONFIG_PATH.exists():
        payload = {
            "status": {**AGENT_STATUS, "lastCheckedAt": now},
            "signals": [],
            "modelValidation": validate_model_examples(),
            "agentReports": [],
        }
        update_agent_status(configured=False, enabled=False, error="api_agent_config.local.json 없음")
        with AGENT_LOCK:
            AGENT_CACHE.update({"expires_at": now + 60, "payload": payload, "key": cache_key})
        return payload

    config = read_json(AGENT_CONFIG_PATH, {})
    enabled = bool(config.get("enabled"))
    update_agent_status(configured=True, enabled=enabled, error=None)
    if not enabled:
        payload = {
            "status": {**AGENT_STATUS, "enabled": False, "error": "에이전트 비활성화"},
            "signals": [],
            "modelValidation": validate_model_examples(),
            "agentReports": [],
        }
        with AGENT_LOCK:
            AGENT_CACHE.update({"expires_at": now + 60, "payload": payload, "key": cache_key})
        return payload

    naver_config = config.get("naver", {})
    weather_config = config.get("weather", {})
    locations = config.get("locations") or AGENT_DEFAULT_LOCATIONS
    pest_words = config.get("pests") or list(AGENT_PEST_WORDS.values())
    datalab = {}
    if naver_config.get("datalabEnabled"):
        try:
            datalab = fetch_naver_datalab_signal(naver_config, pest_words)
            update_agent_status(naverDatalab="ok")
        except Exception as exc:
            update_agent_status(naverDatalab=f"error: {exc}")

    signals = []
    agent_reports = []
    search_blocked_error = None
    for location in locations:
        weather = {"score": 0}
        if weather_config.get("enabled"):
            try:
                weather = fetch_local_weather_signal(location)
                weather_status = "ok" if "reason" not in weather else weather["reason"]
                update_agent_status(kmaWeather=weather_status, weatherData=weather_status)
            except Exception as exc:
                weather = {"score": 0, "error": str(exc)}
                update_agent_status(kmaWeather=f"error: {exc}", weatherData=f"error: {exc}")
        for label, pest_word in AGENT_PEST_WORDS.items():
            if pest_word not in pest_words:
                continue
            search = {"score": 0, "total": 0, "examples": []}
            if naver_config.get("searchEnabled"):
                if search_blocked_error:
                    search = {"score": 0, "total": 0, "examples": [], "error": search_blocked_error}
                else:
                    try:
                        search = fetch_naver_search_signal(naver_config, location, pest_word)
                        if search.get("error") and "401" in search["error"]:
                            search_blocked_error = search["error"]
                            update_agent_status(naverSearch=f"error: {search_blocked_error}")
                        else:
                            update_agent_status(naverSearch="ok")
                    except Exception as exc:
                        search = {"score": 0, "total": 0, "examples": [], "error": str(exc)}
                        if "401" in str(exc) or "Unauthorized" in str(exc):
                            search_blocked_error = str(exc)
                        update_agent_status(naverSearch=f"error: {exc}")
            trend = datalab.get(pest_word, {"score": 0, "growth": 0})
            model_text = f"{location}에 {pest_word}가 있습니다."
            model_result = predict_payload(model_text)
            model_score = int(model_result["topPrediction"]["probability"] * 25) if model_result["topPrediction"]["label"] == label else 0
            knowledge = knowledge_signal(label, location, weather)
            risk = min(
                100,
                search.get("score", 0)
                + trend.get("score", 0)
                + weather.get("score", 0)
                + model_score
                + knowledge.get("score", 0),
            )
            trend_growth = float(trend.get("growth", 0) or 0)
            forecast_score = min(100, risk + (8 if trend_growth > 0.2 else 0) + (5 if weather.get("score", 0) >= 20 else 0))
            evidence, forecast = build_evidence(location, pest_word, search, trend, weather, model_result, knowledge, forecast_score)
            signal = {
                "location": location,
                "pestLabel": label,
                "pestName": PEST_LABELS.get(label, pest_word),
                "risk": risk,
                "forecast": forecast,
                "evidence": evidence,
                "search": search,
                "trend": trend,
                "weather": weather,
                "knowledge": knowledge,
                "model": model_result,
            }
            signals.append(signal)
            if forecast_score >= 45:
                agent_reports.append(
                    {
                        "id": f"agent-{location}-{label}",
                        "source": "agent",
                        "text": f"{location} {pest_word} 7일 예측 {forecast['level']}",
                        "location": location,
                        "pest_label": label,
                        "pest_name": PEST_LABELS.get(label, pest_word),
                        "confidence": forecast_score / 100,
                        "status": "active",
                        "created_at": now,
                        "coords": LOCATION_COORDS.get(location),
                        "agent": {
                            "risk": risk,
                            "forecast": forecast,
                            "searchTotal": search.get("total", 0),
                            "trendGrowth": trend.get("growth", 0),
                        },
                        "evidence": evidence,
                    }
                )

    try:
        max_per_location = int(config.get("maxForecastsPerLocation", 2) or 2)
    except (TypeError, ValueError):
        max_per_location = 2
    if max_per_location > 0:
        grouped_reports = {}
        for report in agent_reports:
            grouped_reports.setdefault(report["location"], []).append(report)
        limited_reports = []
        for reports in grouped_reports.values():
            limited_reports.extend(
                sorted(reports, key=lambda item: item.get("confidence", 0), reverse=True)[:max_per_location]
            )
        agent_reports = sorted(limited_reports, key=lambda item: item.get("confidence", 0), reverse=True)

    payload = {
        "status": {**AGENT_STATUS, "lastCheckedAt": int(time.time())},
        "signals": sorted(signals, key=lambda item: item["risk"], reverse=True),
        "modelValidation": validate_model_examples(),
        "agentReports": agent_reports,
        "forecastLimitPerLocation": max_per_location,
    }
    with AGENT_LOCK:
        AGENT_CACHE.update({"expires_at": now + AGENT_CACHE_SECONDS, "payload": payload, "key": cache_key})
    return payload


def extract_location(text):
    normalized_text = strip_korean_particles(text)
    for location in sorted(LOCATION_COORDS, key=len, reverse=True):
        if location in text or location in normalized_text:
            return location

    match = re.search(r"([가-힣A-Za-z0-9]+)(역|동|구|시|군|읍|면)", normalized_text)
    if match:
        return "".join(match.groups())
    return "위치 미확인"


def extract_keyword_label(text):
    normalized_text = strip_korean_particles(text)
    tokens = set(normalized_text.split())
    for label, keywords in PEST_KEYWORDS.items():
        for keyword in sorted(keywords, key=len, reverse=True):
            normalized_keyword = normalize_user_text(keyword)
            if keyword.lower() in str(text).lower() or normalized_keyword in tokens or normalized_keyword in normalized_text:
                return label
    return None


def apply_keyword_prior(predictions, keyword_label):
    if not keyword_label or keyword_label == "none":
        return predictions
    adjusted = []
    total = 0.0
    for prediction in predictions:
        probability = float(prediction["probability"])
        if prediction["label"] == keyword_label:
            probability = min(0.97, probability + 0.35)
        else:
            probability *= 0.9
        item = {**prediction, "probability": probability}
        adjusted.append(item)
        total += probability
    if total <= 0:
        return predictions
    for item in adjusted:
        item["probability"] = item["probability"] / total
    return sorted(adjusted, key=lambda item: item["probability"], reverse=True)


def verify_report(text, predictions):
    top = predictions[0]
    keyword_label = extract_keyword_label(text)
    location = extract_location(text)
    confidence = top["probability"]
    checks = {
        "hasLocation": location != "위치 미확인",
        "hasPestKeyword": keyword_label is not None,
        "modelMatchesKeyword": keyword_label is None or top["label"] == keyword_label,
        "highEnoughConfidence": confidence >= 0.45,
        "notNone": top["label"] != "none",
    }
    score = sum(1 for value in checks.values() if value)
    return {
        "location": location,
        "keywordLabel": keyword_label,
        "checks": checks,
        "score": score,
        "decision": "확인 권장" if score >= 4 else "수동 검토 필요",
    }


def predict_payload(text):
    normalized_text = strip_korean_particles(text)
    keyword_label = extract_keyword_label(text)
    predictions = apply_keyword_prior(MODEL.predict(text), keyword_label)
    verification = verify_report(text, predictions)
    return {
        "text": text,
        "normalizedText": normalized_text,
        "keywordLabel": keyword_label,
        "inputAnalysis": {
            "correctedText": normalize_user_text(text),
            "handledTyposSpacingEnglish": normalize_user_text(text) != str(text or "").lower().strip(),
        },
        "predictions": predictions,
        "topPrediction": predictions[0],
        "verification": verification,
    }


def load_csv_reports():
    reports = []
    csv_path = BASE_DIR / "sample_pest_sns.csv"
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for index, row in enumerate(reader):
            if row.get("is_real") != "1":
                continue
            label = row.get("pest_label", "none")
            if label == "none":
                continue
            location = row.get("location") or extract_location(row.get("text", ""))
            reports.append(
                {
                    "id": f"sample-{index}",
                    "source": "sample",
                    "text": row.get("text", ""),
                    "location": location,
                    "pest_label": label,
                    "pest_name": PEST_LABELS.get(label, label),
                    "confidence": 0.72,
                    "status": "active",
                    "created_at": 1782700000 - index,
                    "coords": LOCATION_COORDS.get(location),
                }
            )
    return reports


def load_user_reports():
    with REPORTS_LOCK:
        reports = read_json(REPORTS_PATH, [])
    valid_reports = []
    for report in reports if isinstance(reports, list) else []:
        coords = normalize_coords(report.get("coords")) or LOCATION_COORDS.get(report.get("location"))
        report["coords"] = coords
        valid_reports.append(report)
    return valid_reports


def update_user_report(report_id, updates):
    changed = False
    with REPORTS_LOCK:
        reports = read_json(REPORTS_PATH, [])
        for report in reports if isinstance(reports, list) else []:
            if report.get("id") == report_id:
                report.update(updates)
                changed = True
                break
        if changed:
            write_json(REPORTS_PATH, reports)
    return changed


def insert_user_report(report):
    with REPORTS_LOCK:
        reports = read_json(REPORTS_PATH, [])
        if not isinstance(reports, list):
            reports = []
        reports.insert(0, report)
        write_json(REPORTS_PATH, reports)


def update_public_status(**kwargs):
    PUBLIC_DATA_STATUS.update(kwargs)
    PUBLIC_DATA_STATUS["lastCheckedAt"] = int(time.time())


def fetch_public_data():
    now = int(time.time())
    if PUBLIC_DATA_CACHE["expires_at"] > now:
        if PUBLIC_DATA_CACHE["status"]:
            PUBLIC_DATA_STATUS.update(PUBLIC_DATA_CACHE["status"])
        return PUBLIC_DATA_CACHE["reports"]

    if not PUBLIC_CONFIG_PATH.exists():
        update_public_status(
            configured=False,
            enabled=False,
            fetched=0,
            active=0,
            filteredResolved=0,
            error="public_data_config.local.json 없음",
        )
        PUBLIC_DATA_CACHE.update(
            {
                "expires_at": now + PUBLIC_DATA_CACHE_SECONDS,
                "reports": [],
                "status": dict(PUBLIC_DATA_STATUS),
            }
        )
        return []

    config = read_json(PUBLIC_CONFIG_PATH, {})
    enabled = bool(config.get("enabled"))
    keyword = config.get("keyword", "해충")
    update_public_status(configured=True, enabled=enabled, keyword=keyword, error=None)
    if not enabled:
        update_public_status(fetched=0, active=0, filteredResolved=0, error="공공데이터 연동 비활성화")
        PUBLIC_DATA_CACHE.update(
            {
                "expires_at": now + PUBLIC_DATA_CACHE_SECONDS,
                "reports": [],
                "status": dict(PUBLIC_DATA_STATUS),
            }
        )
        return []

    params = {
        "serviceKey": config.get("serviceKey", ""),
        "keyword": keyword,
        "page": 1,
        "perPage": 50,
        "returnType": "JSON",
    }
    endpoint = config.get("endpoint", "")
    url = endpoint + ("&" if "?" in endpoint else "?") + urlencode(params)
    try:
        with urlopen(url, timeout=8) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        update_public_status(fetched=0, active=0, filteredResolved=0, error=str(exc))
        PUBLIC_DATA_CACHE.update(
            {
                "expires_at": now + min(60, PUBLIC_DATA_CACHE_SECONDS),
                "reports": [],
                "status": dict(PUBLIC_DATA_STATUS),
            }
        )
        return []

    rows = payload.get("data") or payload.get("items") or payload.get("response", {}).get("body", {}).get("items", [])
    if isinstance(rows, dict):
        rows = rows.get("item", [])
    if not isinstance(rows, list):
        update_public_status(fetched=0, active=0, filteredResolved=0, error="응답에서 목록을 찾지 못함")
        PUBLIC_DATA_CACHE.update(
            {
                "expires_at": now + min(60, PUBLIC_DATA_CACHE_SECONDS),
                "reports": [],
                "status": dict(PUBLIC_DATA_STATUS),
            }
        )
        return []

    resolved_field = config.get("resolvedField", "status")
    resolved_values = {str(v).lower() for v in config.get("resolvedValues", [])}
    reports = []
    filtered_resolved = 0
    for index, row in enumerate(rows):
        if str(row.get(resolved_field, "")).lower() in resolved_values:
            filtered_resolved += 1
            continue
        text = " ".join(str(v) for v in row.values())
        if keyword not in text and not extract_keyword_label(text):
            continue
        prediction = predict_payload(text)
        label = prediction["topPrediction"]["label"]
        if label == "none":
            continue
        location = prediction["verification"]["location"]
        reports.append(
            {
                "id": f"public-{index}",
                "source": "public-data",
                "text": text[:240],
                "location": location,
                "pest_label": label,
                "pest_name": PEST_LABELS.get(label, label),
                "confidence": prediction["topPrediction"]["probability"],
                "status": "active",
                "created_at": int(time.time()) - index,
                "coords": LOCATION_COORDS.get(location),
            }
        )

    update_public_status(
        fetched=len(rows),
        active=len(reports),
        filteredResolved=filtered_resolved,
        error=None,
    )
    PUBLIC_DATA_CACHE.update(
        {
            "expires_at": now + PUBLIC_DATA_CACHE_SECONDS,
            "reports": reports,
            "status": dict(PUBLIC_DATA_STATUS),
        }
    )
    return reports


def active_reports():
    agent = run_pest_agent()
    reports = fetch_public_data() + load_social_reports() + agent.get("agentReports", []) + load_user_reports()
    return [r for r in reports if r.get("status") not in {"resolved", "rejected"}]


def aggregate_reports(reports):
    buckets = {}
    for report in reports:
        location = report.get("location") or "위치 미확인"
        coords = report.get("coords") or LOCATION_COORDS.get(location)
        if not coords:
            continue
        bucket = buckets.setdefault(
            location,
            {
                "location": location,
                "lat": coords[0],
                "lng": coords[1],
                "total": 0,
                "severity": 0,
                "pests": {},
                "reports": [],
            },
        )
        label = report.get("pest_label", "none")
        confidence = float(report.get("confidence") or 0.5)
        bucket["total"] += 1
        bucket["severity"] += max(1, round(confidence * 3))
        bucket["pests"][label] = bucket["pests"].get(label, 0) + 1
        bucket["reports"].append(report)

    for bucket in buckets.values():
        bucket["dominantPest"] = max(bucket["pests"], key=bucket["pests"].get)
        bucket["level"] = "높음" if bucket["severity"] >= 8 else "중간" if bucket["severity"] >= 4 else "낮음"
    return sorted(buckets.values(), key=lambda item: item["severity"], reverse=True)


def compact_evidence(evidence, limit=3):
    compacted = []
    for item in (evidence or [])[:limit]:
        compacted.append(
            {
                "type": item.get("type"),
                "title": clean_text(item.get("title", ""), max_length=80),
                "detail": clean_text(item.get("detail", ""), max_length=120),
            }
        )
    return compacted


def compact_report(report):
    return {
        "id": report.get("id"),
        "source": report.get("source"),
        "text": clean_text(report.get("text", ""), max_length=160),
        "location": report.get("location"),
        "pest_label": report.get("pest_label"),
        "pest_name": report.get("pest_name"),
        "confidence": report.get("confidence"),
        "status": report.get("status"),
        "created_at": report.get("created_at"),
        "coords": normalize_coords(report.get("coords")),
        "agent": report.get("agent"),
        "evidence": compact_evidence(report.get("evidence")),
    }


def compact_agent_signal(signal):
    return {
        "location": signal.get("location"),
        "pestLabel": signal.get("pestLabel"),
        "pestName": signal.get("pestName"),
        "risk": signal.get("risk"),
        "forecast": signal.get("forecast"),
        "evidence": compact_evidence(signal.get("evidence")),
        "trend": {"growth": signal.get("trend", {}).get("growth", 0)},
        "model": {"topPrediction": signal.get("model", {}).get("topPrediction", {})},
    }


def compact_agent_payload(payload, limit=8):
    return {
        "status": payload.get("status", {}),
        "signals": [compact_agent_signal(signal) for signal in payload.get("signals", [])[:limit]],
        "modelValidation": payload.get("modelValidation", {}),
        "agentReports": [compact_report(report) for report in payload.get("agentReports", [])],
        "forecastLimitPerLocation": payload.get("forecastLimitPerLocation", 2),
    }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BASE_DIR), **kwargs)

    def send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        use_gzip = "gzip" in self.headers.get("Accept-Encoding", "").lower() and len(body) >= JSON_GZIP_MIN_BYTES
        if use_gzip:
            body = gzip.compress(body, compresslevel=6)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, message, status=400):
        self.send_json({"error": message}, status=status)

    def read_body(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        if length > MAX_BODY_BYTES:
            raise ValueError("요청 본문이 너무 큽니다.")
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError("JSON 형식이 올바르지 않습니다.") from exc

    def do_GET(self):
        try:
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)
            if parsed.path == "/api/reports":
                reports = active_reports()
                compact = params.get("compact", ["0"])[0] == "1"
                response_reports = [compact_report(report) for report in reports] if compact else reports
                self.send_json(
                    {
                        "reports": response_reports,
                        "locations": [] if compact else aggregate_reports(reports),
                        "publicData": PUBLIC_DATA_STATUS,
                    }
                )
                return
            if parsed.path == "/api/review-reports":
                reports = [r for r in load_user_reports() if r.get("status") in {"pending", "active"}]
                self.send_json({"reports": reports})
                return
            if parsed.path == "/api/public-data-status":
                fetch_public_data()
                self.send_json(PUBLIC_DATA_STATUS)
                return
            if parsed.path == "/api/agent-summary":
                payload = run_pest_agent(force=params.get("refresh", ["0"])[0] == "1")
                if params.get("detail", ["0"])[0] == "1":
                    self.send_json(payload)
                else:
                    self.send_json(compact_agent_payload(payload))
                return
            if parsed.path == "/api/predict":
                text = clean_text(parse_qs(parsed.query).get("text", [""])[0])
                if not text:
                    self.send_error_json("text가 비어 있습니다.")
                    return
                self.send_json(predict_payload(text))
                return
            return super().do_GET()
        except Exception as exc:
            self.send_error_json(f"서버 처리 오류: {exc}", status=500)

    def do_POST(self):
        try:
            parsed = urlparse(self.path)
            if parsed.path == "/api/predict":
                text = clean_text(self.read_body().get("text", ""))
                if not text:
                    self.send_error_json("text가 비어 있습니다.")
                    return
                self.send_json(predict_payload(text))
                return
            if parsed.path == "/api/reports":
                body = self.read_body()
                text = clean_text(body.get("text", ""))
                if not text:
                    self.send_error_json("신고 문장이 비어 있습니다.")
                    return
                prediction = predict_payload(text)
                top = prediction["topPrediction"]
                verification = prediction["verification"]
                coords = normalize_coords(body.get("coords")) or LOCATION_COORDS.get(body.get("location") or verification["location"])
                location = clean_text(body.get("location") or verification["location"], max_length=80)
                report = {
                    "id": f"user-{int(time.time() * 1000)}",
                    "source": "user",
                    "text": text,
                    "location": location,
                    "pest_label": top["label"],
                    "pest_name": top["name"],
                    "confidence": top["probability"],
                    "status": "pending",
                    "created_at": int(time.time()),
                    "verification": verification,
                    "coords": coords,
                    "place": body.get("place") if isinstance(body.get("place"), dict) else None,
                }
                insert_user_report(report)
                self.send_json({"report": report, "prediction": prediction}, status=201)
                return
            if parsed.path.startswith("/api/reports/") and parsed.path.endswith("/verify"):
                report_id = parsed.path.split("/")[3]
                if not update_user_report(report_id, {"status": "active", "verified_at": int(time.time())}):
                    self.send_error_json("신고를 찾지 못했습니다.", status=404)
                    return
                self.send_json({"ok": True})
                return
            if parsed.path.startswith("/api/reports/") and parsed.path.endswith("/resolve"):
                report_id = parsed.path.split("/")[3]
                if not update_user_report(report_id, {"status": "resolved", "resolved_at": int(time.time())}):
                    self.send_error_json("신고를 찾지 못했습니다.", status=404)
                    return
                self.send_json({"ok": True})
                return
            self.send_json({"error": "not found"}, status=404)
        except ValueError as exc:
            self.send_error_json(str(exc), status=400)
        except Exception as exc:
            self.send_error_json(f"서버 처리 오류: {exc}", status=500)


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Pest dashboard running at http://{HOST}:{PORT}/pest_map.html")
    server.serve_forever()


if __name__ == "__main__":
    main()
