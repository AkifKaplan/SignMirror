"""Öğretici (tutorial) mantığı — iki yönlü kelime alıştırması ve ipucu sistemi.

İki mod:
  * ``sign``  — Kelime → İşaret: program rastgele bir kelime verir, kullanıcı kamerada
    harf harf işaretler. Referans el varsayılan olarak gizlidir; ipuçlarıyla açılır.
  * ``read``  — İşaret → Kelime: program kelimeyi el işareti görselleriyle gösterir,
    kullanıcı kelimenin yazılı halini girer. İpucu bir sonraki harfi açar.

Bu modül Qt'ye bağımlı değildir, birim testlerle doğrudan sınanabilir.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from modules.reference_manager import CHAR_TO_SIGN_ID, TURKISH_UPPER_MAP, normalize_turkish_word

MODE_SIGN = "sign"   # Kelime → İşaret (kamera)
MODE_READ = "read"   # İşaret → Kelime (yazı)

# Zorluk seviyesine göre Türkçe kelime bankası (yalnızca desteklenen harfler).
WORD_BANK: Dict[str, List[str]] = {
    "kolay": [
        "EV", "AT", "SU", "EL", "AY", "AL", "OK", "YOL", "KAR", "GÖZ",
        "BAL", "TAŞ", "SES", "KUŞ", "DAL", "GÜL", "BEN", "SEN", "ODA", "ARI",
    ],
    "orta": [
        "KEDİ", "KUZU", "MASA", "OKUL", "KALEM", "ELMA", "BALIK", "DENİZ",
        "ÇİÇEK", "KİTAP", "SABAH", "GÜNEŞ", "YILDIZ", "KAPI", "SEVGİ", "DOST",
    ],
    "zor": [
        "MERHABA", "TEŞEKKÜR", "ARKADAŞ", "BİLGİSAYAR", "ÖĞRETMEN",
        "KELEBEK", "PENCERE", "YAĞMUR", "ÇİKOLATA", "KAPLUMBAĞA", "TÜRKİYE",
    ],
}

DIFFICULTY_LABELS: Dict[str, str] = {"kolay": "Kolay", "orta": "Orta", "zor": "Zor"}

# Puanlama
POINTS_PER_LETTER = 10
HINT_PENALTY = 4
MAX_SIGN_HINT_LEVEL = 2  # 1: tarif, 2: referans el görseli


def sign_key_sequence(text: str) -> List[str]:
    """Metni işaret kimliği dizisine çevirir (Ç/C, Ö/O gibi aynı işaretli harfler eşitlenir)."""
    return [CHAR_TO_SIGN_ID[ch] for ch in normalize_turkish_word(text)]


def answers_match(answer: str, target: str) -> bool:
    """Kullanıcının yazdığı cevap, hedef kelimeyle aynı işaret dizisini veriyor mu?

    Parmak alfabesinde Ç–C, Ğ–G, İ–I, Ö–O, Ş–S, Ü–U aynı işaretle gösterildiği için
    görsellerden okunan cevapta bu harfler birbirinin yerine kabul edilir.
    """
    a, t = sign_key_sequence(answer), sign_key_sequence(target)
    return bool(t) and a == t


def turkish_upper(text: str) -> str:
    return text.strip().translate(TURKISH_UPPER_MAP).upper()


@dataclass
class TutorialStats:
    solved: int = 0
    attempted: int = 0
    skipped: int = 0
    hints_used: int = 0
    streak: int = 0
    best_streak: int = 0
    score: int = 0

    def summary_line(self) -> str:
        return (
            f"Puan {self.score} · Doğru {self.solved}/{self.attempted} · "
            f"Seri {self.streak} (en iyi {self.best_streak}) · İpucu {self.hints_used}"
        )


@dataclass
class TutorialChallenge:
    """Tek bir kelime sorusu."""

    mode: str
    word: str                       # Görüntülenecek büyük harfli kelime (ör. "KEDİ")
    letters: List[str]              # normalize_turkish_word çıktısı
    revealed: set = field(default_factory=set)   # read modu: açılan harf indeksleri
    sign_hint_levels: Dict[int, int] = field(default_factory=dict)  # sign modu: harf→ipucu seviyesi
    hints_used: int = 0
    wrong_attempts: int = 0
    finished: bool = False
    success: bool = False

    # --- Ortak -----------------------------------------------------------
    def points(self) -> int:
        base = POINTS_PER_LETTER * len(self.letters)
        penalty = HINT_PENALTY * self.hints_used + 2 * self.wrong_attempts
        return max(len(self.letters), base - penalty)

    # --- İşaret → Kelime (read) -----------------------------------------
    def reveal_next_letter(self) -> Optional[int]:
        """Henüz açılmamış ilk harfi açar ve indeksini döndürür. Hepsi açıksa None."""
        for idx in range(len(self.letters)):
            if idx not in self.revealed:
                self.revealed.add(idx)
                self.hints_used += 1
                return idx
        return None

    def masked_word(self) -> str:
        """Açılan harfler görünür, diğerleri '_' olarak gösterilir: 'K _ D _'."""
        return " ".join(ch if i in self.revealed else "_" for i, ch in enumerate(self.letters))

    def check_answer(self, answer: str) -> bool:
        if self.finished:
            return self.success
        if answers_match(answer, self.word):
            self.finished = True
            self.success = True
            return True
        self.wrong_attempts += 1
        return False

    def compare_letters(self, answer: str) -> List[Optional[bool]]:
        """Harf harf karşılaştırma (yanlış cevap sonrası yeşil/kırmızı gösterim için)."""
        given = sign_key_sequence(answer)
        target = sign_key_sequence(self.word)
        out: List[Optional[bool]] = []
        for i, key in enumerate(target):
            out.append(None if i >= len(given) else given[i] == key)
        return out

    # --- Kelime → İşaret (sign) -----------------------------------------
    def sign_hint_level(self, letter_index: int) -> int:
        return self.sign_hint_levels.get(letter_index, 0)

    def escalate_sign_hint(self, letter_index: int) -> int:
        """Harf için ipucu seviyesini bir artırır (en fazla MAX_SIGN_HINT_LEVEL)."""
        level = self.sign_hint_level(letter_index)
        if level >= MAX_SIGN_HINT_LEVEL:
            return level
        level += 1
        self.sign_hint_levels[letter_index] = level
        self.hints_used += 1
        return level


class TutorialEngine:
    """Rastgele kelime seçimi, soru akışı ve istatistik yönetimi."""

    def __init__(self, seed: Optional[int] = None, word_bank: Optional[Dict[str, Sequence[str]]] = None) -> None:
        self._rng = random.Random(seed)
        bank = word_bank or WORD_BANK
        # Desteklenmeyen karakter içeren kelimeleri ele
        self.word_bank: Dict[str, List[str]] = {
            level: [w for w in words if normalize_turkish_word(w) and len(normalize_turkish_word(w)) == len(w)]
            for level, words in bank.items()
        }
        self.stats = TutorialStats()
        self.current: Optional[TutorialChallenge] = None
        self._recent: List[str] = []

    def pick_word(self, difficulty: str) -> str:
        pool = self.word_bank.get(difficulty) or [w for ws in self.word_bank.values() for w in ws]
        fresh = [w for w in pool if w not in self._recent] or pool
        word = self._rng.choice(fresh)
        self._recent.append(word)
        self._recent = self._recent[-max(1, len(pool) // 2):]
        return word

    def new_challenge(self, mode: str, difficulty: str = "kolay", word: Optional[str] = None) -> TutorialChallenge:
        if self.current is not None and not self.current.finished:
            # Bitmemiş soru yeni soruya geçilince atlanmış sayılır
            self._register_finish(self.current, skipped=True)
        chosen = turkish_upper(word) if word else self.pick_word(difficulty)
        self.current = TutorialChallenge(mode=mode, word=chosen, letters=normalize_turkish_word(chosen))
        self.stats.attempted += 1
        return self.current

    def use_hint(self) -> None:
        self.stats.hints_used += 1

    def complete_current(self) -> int:
        """Mevcut soruyu başarılı bitirir, kazanılan puanı döndürür."""
        if self.current is None:
            return 0
        self.current.finished = True
        self.current.success = True
        return self._register_finish(self.current, skipped=False)

    def skip_current(self) -> None:
        if self.current is not None and not self.current.finished:
            self.current.finished = True
            self._register_finish(self.current, skipped=True)

    def _register_finish(self, ch: TutorialChallenge, skipped: bool) -> int:
        ch.finished = True
        if skipped:
            self.stats.skipped += 1
            self.stats.streak = 0
            return 0
        pts = ch.points()
        self.stats.solved += 1
        self.stats.score += pts
        self.stats.streak += 1
        self.stats.best_streak = max(self.stats.best_streak, self.stats.streak)
        return pts
