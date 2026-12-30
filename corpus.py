"""Reconstruct selected passages from three local editions. No ML model involved."""
from pathlib import Path
import hashlib
import re
import unicodedata
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
LANGS = ("ko", "en", "ru")
# Inclusive 1-based line numbers. Headings, notes and afterword are excluded.
BOOKS = {
    "ko": ("veg_kor.txt", "utf-8-sig", [(135,1077),(1087,2431),(2441,3493)]),
    "en": ("veg_eng.txt", "cp1251", [(6,375),(377,817),(819,1159)]),
    "ru": ("veg_rus.txt", "utf-8-sig", [(7,409),(411,995),(997,1495)])
}

def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def read_book(path, enc):
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode(enc)
    return unicodedata.normalize("NFC", text.replace("\r\n","\n").replace("\r","\n"))

def pieces(line, lang):
    """Технические сегменты по пунктуации. Ручная проверка нужна даже при равных длинах."""
    line = " ".join(line.replace("*", " ").split())
    if not re.search("[A-Za-zА-Яа-яЁё가-힣]", line):
        return []
    parts = []
    pos = 0
    for m in re.finditer(r'[.!?…]+[”’»"]*(?=\s+|$)',line):
        s = line[pos:m.end()].strip()
        rest = line[m.end():].lstrip()
        if lang == "en" and (re.search(r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|St|[A-Z])|[ap]\.m)\.$",s) or rest[:1].islower()):
            continue
        if lang == "ru" and re.match(r"[–—-]?\s*[а-яё]",rest):
            continue
        if lang == "ko" and s.endswith("…") and rest:
            continue
        parts.append(s)
        pos=m.end()
    if line[pos:].strip():
        parts.append(line[pos:].strip())
    return parts

def segment(raw_dir, check=True):
    output = {}
    manifest = {}
    for lang,(name,enc,ranges) in BOOKS.items():
        text = read_book(Path(raw_dir)/name, enc)
        manifest[lang] = dict(file=name, normalized_sha256=digest(text))
        lines=text.split("\n")
        for part,(start,end) in enumerate(ranges,1):
            items=[]
            for no in range(start,end+1):
                group=pieces(lines[no-1],lang)
                for i,s in enumerate(group):
                    items.append(dict(text=s, line=no, first=i==0, last=i==len(group)-1))
            output[lang,part]=items
    if check and manifest!=json.loads((ROOT/"data/sources.json").read_text(encoding="utf-8")):
        raise ValueError("Исходные тексты или их разбиение на строки отличаются от изданий проекта.")
    return output,manifest

def fragment(segments,lang,part,start,n):
    group=segments[lang,part][start-1:start-1+n]
    if start<1 or n<=0 or len(group)!=n:
        raise ValueError("Некорректная ссылка на фрагмент")
    return " ".join(t['text'] for t in group)

def index_table():
    a=pd.read_csv(ROOT/"data/alignment.csv")
    if len(a)!=300 or not a.id.is_unique or a.groupby("part").size().to_dict()!={1:100,2:100,3:100}:
        raise ValueError("Проверьте размер и состав выборки.")
    for lang in LANGS:
        for part,sub in a.groupby('part'):
            used=set()
            for row in sub.to_dict("records"):
                s,n=row[lang+"_start"],row[lang+"_n"]
                ids=set(range(s,s+n))
                if s<1 or n<1 or used.intersection(ids):
                    raise ValueError(f"Пересечение фрагментов в части {part}, {lang}")
                used.update(ids)
    return a

def reconstruct(raw_dir):
    index=index_table()
    segments,_=segment(raw_dir)
    for lang in LANGS:
        texts=[]
        for r in index.to_dict("records"):
            s,n=r[lang+"_start"],r[lang+"_n"]
            piece=fragment(segments,lang,r['part'],s,n)
            if not piece or digest(piece)!=r[lang+"_sha256"]:
                raise ValueError("Текст изменился: "+r["id"]+" "+lang)
            texts.append(piece)
        if len(set(t.casefold() for t in texts))!=len(index):
            raise ValueError("Обнаружены дубликаты: "+lang)
        index[lang]=texts
    return index
