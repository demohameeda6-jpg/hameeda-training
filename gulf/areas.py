import re

from .language import norm

AREAS = {
    "Dubai Marina": ["marina", "دبي مارينا", "مرسى دبي", "المارينا"],
    "Downtown Dubai": ["downtown", "داون تاون", "وسط مدينة دبي"],
    "Business Bay": ["businessbay", "الخليج التجاري", "بزنس باي", "بيزنس باي"],
    "Jumeirah Village Circle": ["jvc", "قرية جميرا الدائرية", "جي في سي"],
    "Jumeirah Village Triangle": ["jvt", "مثلث قرية جميرا"],
    "Jumeirah Lake Towers": ["jlt", "jumeirah lakes towers", "ابراج بحيرات جميرا"],
    "Jumeirah Beach Residence": ["jbr", "جميرا بيتش ريزيدنس"],
    "Palm Jumeirah": ["the palm", "palm jumeira", "نخلة جميرا"],
    "Dubai Hills Estate": ["dubai hills", "دبي هيلز"],
    "Dubai Creek Harbour": ["creek harbour", "dubai creek harbor", "خور دبي"],
    "Dubai South": ["دبي الجنوب"],
    "Dubai Silicon Oasis": ["dso", "واحة دبي للسيليكون"],
    "Arabian Ranches": ["المرابع العربية"],
    "Damac Hills 2": ["akoya oxygen", "داماك هيلز 2"],
    "Damac Hills": ["داماك هيلز"],
    "Dubai Sports City": ["sports city", "مدينة دبي الرياضية"],
    "Dubai International City": ["international city", "المدينة العالمية"],
    "Al Furjan": ["الفرجان"],
    "Al Barsha": ["البرشاء"],
    "Arjan": ["ارجان"],
    "Deira": ["ديرة"],
    "Bur Dubai": ["بر دبي"],
    "Al Nahda": ["النهدة"],
    "Motor City": ["motorcity", "موتور سيتي"],
    "Town Square": ["تاون سكوير"],
    "Dubai Harbour": ["dubai harbor", "دبي هاربر"],
    "City Walk": ["سيتي ووك"],
    "Meydan": ["ميدان"],
    "Dubai Production City": ["impz"],
    "Dubai Investment Park": ["dip"],
    "Dubai Islands": ["جزر دبي"],
    "Bluewaters Island": ["bluewaters", "بلوواترز"],
    "Dubai Land": ["dubailand", "دبي لاند"],
    "Jumeirah Golf Estates": ["jge"],
    "The Greens": ["ذا جرينز"],
    "The Springs": ["الينابيع"],
    "Emirates Hills": ["تلال الامارات"],
    "Discovery Gardens": ["ديسكفري جاردنز"],
    "Dubai Festival City": ["دبي فستيفال سيتي"],
    "Al Jaddaf": ["الجداف"],
    "Dubai Design District": ["d3"],
    "Jebel Ali": ["جبل علي"],
    "Al Quoz": ["القوز"],
    "Al Warqa": ["الورقاء"],
    "Mirdif": ["مردف"],
    "Sobha Hartland": ["شوبا هارتلاند"],
    "Dubai Studio City": ["مدينة دبي للاستوديوهات"],
    "Dubai Maritime City": ["مدينة دبي الملاحية"],
    "Tilal Al Ghaf": ["تلال الغاف"],
    "Dubai Internet City": ["مدينة دبي للانترنت"],
    "Dubai Media City": ["مدينة دبي للاعلام"],
    "Dubai Science Park": ["مجمع دبي للعلوم"],
    "Al Wasl": ["الوصل"],
    "Al Satwa": ["السطوة"],
}
ALIASES = {norm(s): k for k, v in AREAS.items() for s in [k, *v]}
PATTERN = re.compile(
    r"(?<!\w)(?:"
    + "|".join(map(re.escape, sorted(ALIASES, key=len, reverse=True)))
    + r")(?!\w)"
)


def locations(text):
    return list(dict.fromkeys(ALIASES[m[0]] for m in PATTERN.finditer(norm(text))))
