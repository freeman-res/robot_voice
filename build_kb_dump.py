#!/usr/bin/env python3
"""Compile the reviewed Russian TSV fact catalog into the authoritative JSON."""
import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "AH": "https://www.timacad.ru/about/istoriia-universiteta",
    "AM": "https://www.timacad.ru/education/instituty/institut-melioratsii-vodnogo-khoziaistva-i-stroitelstva-imeni-a-n-kostiakova/istoriia",
    "AT": "https://www.kaluga.timacad.ru/life/report032_05_24.html",
    "AS": "https://www.timacad.ru/structure",
    "AR": "https://www.timacad.ru/administration",
    "AC": "https://www.timacad.ru/education/instituty/institut-agrobiotekhnologii/kafedra-rastenievodstva-i-lugovykh-ekosistem",
    "AP": "https://www.timacad.ru/about/struktura-universiteta/nauchnye-podrazdeleniia/polevaia-opytnaia-stantsiia/istoriia",
    "AZ": "https://www.timacad.ru/education/instituty/institut-agrobiotekhnologii/kafedra-zemledeliia-i-metodiki-opytnogo-dela/istoriia",
    "AV": "https://www.timacad.ru/education/instituty/institut-sadovodstva-i-landshaftnoi-arkhitektury/kafedra-ovoshchevodstva/istoriia",
    "AN": "https://www.timacad.ru/science/nauchnye-podrazdeleniia",
    "AL": "https://www.timacad.ru/sveden/objects/",
    "AHOST": "https://www.timacad.ru/student-life/studencheskii-gorodok",
    "AD": "https://www.timacad.ru/stati/vazhnaia-informatsiia-dlia-pervokursnikov-i-abiturientov-timiriazevskoi-akademii",
    "AI": "https://project-institute.timacad.ru/education/",
    "AG": "https://www.timacad.ru/sveden/files/zia/B1.O.26_Obschaya_genetika_RPD%2819%29.pdf",
    "AZP": "https://www.timacad.ru/sveden/files/viw/B1.O.38_Integrirovannaya_zaschita_rastenii_RP%285%29.pdf",
    "AY": "https://www.timacad.ru/sveden/files/eig/B1.V.01.04_Programmirovanie_uroghainosti_polevyx_kulytur_RPD.pdf",
    "APRACT": "https://www.timacad.ru/stati/proizvodstvennaia-praktika",
    "MU": "https://www.timacad.ru/uploads/files/20220524/1653386602_Buklet.pdf#page=27",
    "MET": "https://www.timacad.ru/about/struktura-universiteta/nauchnye-podrazdeleniia/meteorologicheskaia-observatoriia-imeni-v-a-mikhelsona",
    "CA": "https://www.fao.org/conservation-agriculture/overview/principles-of-ca",
    "ROT": "https://www.fao.org/family-farming/detail/en/c/1619114/",
    "TILL": "https://www.fao.org/conservation-agriculture/in-practice/minimum-mechanical-soil-disturbance/en/",
    "IPM": "https://www.fao.org/pest-and-pesticide-management/ipm/integrated-pest-management/en/",
    "IRR": "https://www.fao.org/aquastat/en/data-analysis/irrig-water-use/irrig-water-requirement/index.html",
    "IRR2": "https://extension.umn.edu/natural-resources/conservation/agricultural-soil-and-water/irrigation",
    "BIO": "https://openstax.org/books/biology-ap-courses/pages/23-chapter-summary",
    "PHOTO": "https://openstax.org/books/biology-2e/pages/8-1-overview-of-photosynthesis",
    "SOIL": "https://extension.umn.edu/garden-and-home/yard-and-garden/gardening-in-minnesota/soil-testing-for-lawns-and-gardens",
    "SOM": "https://extension.umn.edu/natural-resources/conservation/agricultural-soil-and-water/soil-organic-matter-in-cropping-systems",
    "NPK": "https://extension.umn.edu/garden-and-home/yard-and-garden/gardening-in-minnesota/quick-guide-to-fertilizing-plants",
    "LEG": "https://blog-fruit-vegetable-ipm.extension.umn.edu/2021/04/2021-consideration-minding-your-peas.html",
    "SEED": "https://blog-fruit-vegetable-ipm.extension.umn.edu/2020/04/troubleshooting-seedling-issues.html",
    "WHEAT": "https://extension.umn.edu/agriculture/crop-production/small-grains/late-planting-spring-small-grains",
    "CORN": "https://extension.umn.edu/agriculture/crop-production/corn/growth-and-development",
    "SOY": "https://extension.umn.edu/agriculture/crop-production/soybean/soybean-growth-stages",
    "FORAGE": "https://extension.umn.edu/agriculture/crop-production/forages/forage-grasses-for-pasture-and-hay",
    "DISEASE": "https://apps.extension.umn.edu/garden/diagnose/plant/vegetable/tomato/fruitdiscolored.html",
    "BLIGHT": "https://extension.umn.edu/agriculture/specialty-crops/vegetable-farming/disease-management/late-blight",
    "DRY": "https://extension.umn.edu/agriculture/crop-production/small-grains/drying-wheat-and-barley",
    "NDVI": "https://www.usgs.gov/landsat-missions/landsat-normalized-difference-vegetation-index",
    "RYE": "https://extension.umn.edu/agriculture/crop-production/cover-crops/getting-started-with-cover-crops",
    "BUCK": "https://extension.umn.edu/vegetable-farming-minnesota/cover-crop-selection-vegetable-growers",
    "BEET": "https://blog-crop-news.extension.umn.edu/2026/06/strategic-farming-field-notes-sugar.html",
    "POT": "https://extension.umn.edu/garden-and-home/yard-and-garden/gardening-in-minnesota/growing-potatoes",
    "POLL": "https://extension.umn.edu/agriculture/specialty-crops/pollination/requirements",
    "SUN": "https://www.ndsu.edu/agriculture/extension/publications/sunflower-production-guide",
    "RAPE": "https://www.ndsu.edu/agriculture/sites/default/files/2022-08/a1280.pdf#page=4",
    "YIELD": "https://www.fao.org/4/S2022E/s2022e07.htm",
}


def build(source=ROOT / "kb_facts.tsv"):
    facts, ids = [], set()
    for line_no, line in enumerate(Path(source).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("|")
        if len(fields) != 8:
            raise ValueError("Malformed row {}".format(line_no))
        fid, entity, cat, title, aliases, keywords, answer, sources = fields
        if fid in ids or not title or not answer:
            raise ValueError("Duplicate or incomplete row {}".format(line_no))
        ids.add(fid)
        sids = sources.split(";")
        urls = [SOURCES[s] for s in sids]
        facts.append({"id": fid, "entity": entity, "category": cat, "title": title,
                      "aliases": aliases.split(";"), "keywords": keywords.split(";"), "body": answer,
                      "source": urls[0], "sources": urls, "source_ids": sids,
                      "updated_at": "2026-12-13", "language": "ru"})
    facts.sort(key=lambda r: r["id"])
    by_entity = Counter(row["entity"] for row in facts)
    by_cat = Counter(row["category"] for row in facts)
    return {"meta": {"version": "edu-plus-knowledge-v1", "generated": "2026-12-13",
                     "entities": len(by_entity), "facts": len(facts), "categories": dict(by_cat),
                     "source_count": len({s for r in facts for s in r["sources"]})},
            "entities": [{"id": "academy", "name": "Тимирязевская академия", "facts": by_entity["academy"]},
                         {"id": "crops", "name": "Растениеводство и агрономия", "facts": by_entity["crops"]}],
            "sources": SOURCES, "facts": facts}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "kb_dump.json")
    args = p.parse_args()
    data = build()
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print("Built {} facts from {} sources".format(data["meta"]["facts"], data["meta"]["source_count"]))
