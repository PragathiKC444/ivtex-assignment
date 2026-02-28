from __future__ import annotations

import random
from datetime import datetime, timedelta
from typing import List, Tuple

from .schemas import Complaint, Officer


DEPARTMENTS = ["water", "electricity", "roads", "sanitation", "public_safety"]
LOCATIONS = ["north_zone", "south_zone", "east_zone", "west_zone", "central_zone"]
LANGUAGES = ["en", "es", "hi"]

TEXT_TEMPLATES = {
    "water": {
        "en": [
            "No water supply in my area for two days, urgent help needed.",
            "Water leakage near main street causing wastage.",
            "Low pressure water issue in apartment block.",
        ],
        "es": [
            "No hay suministro de agua en mi zona, es urgente.",
            "Fuga de agua en la calle principal.",
            "Problema de baja presión de agua en el edificio.",
        ],
        "hi": [
            "हमारे इलाके में दो दिन से पानी नहीं आ रहा है, तुरंत मदद चाहिए।",
            "मुख्य सड़क के पास पानी का रिसाव हो रहा है।",
            "अपार्टमेंट में पानी का दबाव बहुत कम है।",
        ],
    },
    "electricity": {
        "en": [
            "Power outage in entire block since night.",
            "Frequent voltage fluctuations damaging appliances.",
            "Street lights not working creating safety issue.",
        ],
        "es": [
            "Corte de energía en todo el bloque desde anoche.",
            "Fluctuaciones de voltaje están dañando aparatos.",
            "Las luces de la calle no funcionan y es peligroso.",
        ],
        "hi": [
            "पूरे ब्लॉक में रात से बिजली नहीं है।",
            "वोल्टेज में उतार-चढ़ाव से उपकरण खराब हो रहे हैं।",
            "सड़क की लाइटें बंद हैं और सुरक्षा समस्या है।",
        ],
    },
    "roads": {
        "en": [
            "Large pothole causing accidents on highway lane.",
            "Road construction left debris and traffic congestion.",
            "Broken traffic signal at busy junction.",
        ],
        "es": [
            "Un gran bache está causando accidentes.",
            "La obra vial dejó escombros y tráfico intenso.",
            "Semáforo dañado en una intersección concurrida.",
        ],
        "hi": [
            "बड़ा गड्ढा हादसों का कारण बन रहा है।",
            "सड़क निर्माण के बाद मलबा पड़ा है और जाम लग रहा है।",
            "व्यस्त चौराहे पर ट्रैफिक सिग्नल खराब है।",
        ],
    },
    "sanitation": {
        "en": [
            "Garbage not collected for a week and foul smell everywhere.",
            "Overflowing dumpsters attracting stray animals.",
            "Sewage blockage causing unhygienic conditions.",
        ],
        "es": [
            "La basura no se recoge desde hace una semana.",
            "Contenedores desbordados atraen animales callejeros.",
            "Bloqueo de alcantarillado causa malas condiciones sanitarias.",
        ],
        "hi": [
            "एक हफ्ते से कचरा नहीं उठाया गया है और बदबू है।",
            "कूड़ेदान भर गए हैं और आवारा जानवर आ रहे हैं।",
            "सीवर जाम होने से अस्वच्छ स्थिति है।",
        ],
    },
    "public_safety": {
        "en": [
            "Unauthorized activity in park late night, immediate action needed.",
            "Harassment complaint near metro station.",
            "Emergency: suspicious object found in public place.",
        ],
        "es": [
            "Actividad no autorizada en el parque, acción inmediata.",
            "Queja de acoso cerca de la estación de metro.",
            "Emergencia: objeto sospechoso en lugar público.",
        ],
        "hi": [
            "पार्क में रात को संदिग्ध गतिविधि हो रही है, तुरंत कार्रवाई करें।",
            "मेट्रो स्टेशन के पास उत्पीड़न की शिकायत।",
            "आपात स्थिति: सार्वजनिक स्थान पर संदिग्ध वस्तु मिली है।",
        ],
    },
}


def generate_officers(num_officers: int = 20, seed: int = 42) -> List[Officer]:
    random.seed(seed)
    officers: List[Officer] = []

    for i in range(num_officers):
        dept = DEPARTMENTS[i % len(DEPARTMENTS)]
        langs = random.sample(LANGUAGES, k=random.randint(1, len(LANGUAGES)))
        officer = Officer(
            officer_id=f"O{i+1:03d}",
            name=f"Officer_{i+1}",
            department=dept,
            skills=[dept, "field_inspection", "case_management"],
            languages=langs,
            regions=random.sample(LOCATIONS, k=2),
            max_daily_capacity=random.randint(8, 20),
            avg_resolution_days=round(random.uniform(2.0, 10.0), 2),
            active_cases=random.randint(0, 25),
        )
        officer.validate()
        officers.append(officer)

    return officers


def _priority_and_eta(department: str, text: str) -> Tuple[str, float]:
    text_l = text.lower()
    high_markers = ["urgent", "immediate", "emergency", "तुरंत", "urgente"]
    medium_markers = ["not working", "problem", "issue", "queja", "शिकायत"]

    base = {
        "public_safety": 2.0,
        "electricity": 3.5,
        "water": 4.0,
        "roads": 5.5,
        "sanitation": 6.0,
    }[department]

    if any(marker in text_l for marker in high_markers):
        priority = "high"
        eta = base + random.uniform(0.5, 2.5)
    elif any(marker in text_l for marker in medium_markers):
        priority = "medium"
        eta = base + random.uniform(2.0, 4.0)
    else:
        priority = "low"
        eta = base + random.uniform(4.0, 8.0)

    return priority, round(eta, 2)


def _choose_target_officer(officers: List[Officer], department: str, language: str) -> str:
    candidates = [o for o in officers if o.department == department and language in o.languages]
    if not candidates:
        candidates = [o for o in officers if o.department == department]
    if not candidates:
        candidates = officers
    return random.choice(candidates).officer_id


def generate_complaints(
    officers: List[Officer],
    num_complaints: int = 1000,
    seed: int = 123,
) -> List[Complaint]:
    random.seed(seed)
    complaints: List[Complaint] = []
    now = datetime.utcnow()

    for i in range(num_complaints):
        department = random.choice(DEPARTMENTS)
        language = random.choice(LANGUAGES)
        text = random.choice(TEXT_TEMPLATES[department][language])
        priority, eta = _priority_and_eta(department, text)

        complaint = Complaint(
            complaint_id=f"C{i+1:05d}",
            user_id=f"U{random.randint(1, 500):04d}",
            created_at=now - timedelta(hours=random.randint(0, 24 * 60)),
            text=text,
            language=language,
            department_hint=department,
            location=random.choice(LOCATIONS),
            audio_path=None,
            video_path=None,
            audio_duration_sec=round(random.uniform(0, 40), 2),
            video_duration_sec=round(random.uniform(0, 60), 2),
            media_size_mb=round(random.uniform(0, 20), 2),
            target_priority=priority,
            target_eta_days=eta,
            target_officer_id=_choose_target_officer(officers, department, language),
        )
        complaint.validate()
        complaints.append(complaint)

    return complaints
