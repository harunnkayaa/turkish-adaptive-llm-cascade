Küçük bir dil modeli, yanılacağı soruları önceden bilebilir mi?

Türkçe haber sınıflandırmasında bunu ölçtüm. İstek önce dizüstümdeki 2B modele gidiyor, yalnızca riskli görünenler daha büyük modele yönlendiriliyor.

1.000 test metninde:

• Küçük model tek başına: %72,5 doğruluk
• Büyük model tek başına: %84,8
• Kaskad: %84,4, isteklerin yalnızca %41'i büyük modele giderek

Beklemediğim sonuç: güven puanını kalibre etmek yönlendirmeyi iyileştirmedi. İşe yarayan, aynı soruyu seçenekleri ters sırayla ikinci kez sormak oldu. Model metinlerin %29'unda cevabını değiştirdi ve bu tutarsızlık en iyi hata sinyali çıktı.

Gizlilik ayrı bir kapı. Politika olmadan yönlendirici, sentetik kimlik bilgisi içeren 53 isteği dışarı gönderdi. Yalnızca metne bakan bir politikayla bu sayı 0'a indi.

Bir not: "büyük model" gerçek bir API değil, yine kendi makinemde çalışan 9B bir model. Sıradaki adım aynı deneyi gerçek bir API ile tekrarlamak.

Kod ve bütün sonuçlar: https://github.com/harunnkayaa/turkish-adaptive-llm-cascade

#NLP #LLM #MachineLearning #Türkçe
