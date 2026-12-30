# Küçük bir dil modeli yanılacağını önceden bilebilir mi?

*Türkçe metinlerde yerel modelden buluta yönlendirme üzerine bir deney*

Bir şirketin her gün binlerce Türkçe metni sınıflandırması gerektiğini düşünün. Hepsini bir bulut modeline gönderirse her istek için para öder ve metni kendi sınırlarının dışına çıkarır. Hepsini dizüstünde çalışan küçük bir modele verirse daha çok hata yapar.

Üçüncü bir yol var: önce küçük modele sormak, yalnızca emin olunmayan istekleri büyük modele göndermek. Bunun işlemesi için küçük modelin nerede yanılacağını tahmin edebilmek gerekiyor. Bu projede bunu ölçtüm.

## Deney

TTC4900 veri setindeki Türkçe haberleri yedi konuya ayırdım. Yerel model Qwen3.5-2B. Bulut rolünü de yine kendi makinemde çalışan Qwen3.5-9B üstlendi, yani sonuçlar gerçek bir API'ye ait değil. Maliyetleri Claude Haiku 5.5 liste fiyatıyla hesapladım.

Veriyi üçe böldüm: 900 metinle hata tahmincisini eğittim, 500 metinle yönlendirme eşiğini seçtim, 1.000 metinle sonucu ölçtüm. Eşiği test verisine bakarak seçseydim sonuçlar olduğundan iyi görünürdü.

Küçük model test metinlerinin %72,5'ini, büyük model %84,8'ini doğru bildi.

## Kalibrasyon işe yaramadı

Hipotezim şuydu: modelin güven puanını kalibre edersem daha iyi yönlendirme yaparım. Olmadı.

Modelin ham güveni zaten dürüsttü. "%70 eminim" dediğinde yaklaşık %70 haklı çıkıyordu. Üzerine eğittiğim lojistik regresyon, isteklerin beşte birini gönderme bütçesinde ham güveni geçemedi (%80,1'e karşı %80,7; fark istatistiksel olarak anlamlı değil).

İzotonik kalibrasyonda bunun matematiksel bir nedeni de var. Bu yöntem puanları yeniden ölçekler ama sıralarını değiştirmez. Belirli bir bütçeyle en riskli istekleri buluta gönderiyorsanız önemli olan sıralamadır. Kalibrasyon, sistemin söylediği sayıyı düzeltir; verdiği kararı değiştirmez.

## İşe yarayan şey: aynı soruyu ters sırayla sormak

Modele yedi seçeneği bir kez normal, bir kez ters sırayla verdim. Metinlerin %29'unda cevabını değiştirdi. Seçeneklerin sırası değişince fikri değişen bir model büyük ihtimalle tahmin ediyordur.

Bu sinyali ekleyince hata tespit gücü (AUROC) 0,78'den 0,85'e çıktı. İsteklerin yaklaşık dörtte birini buluta göndererek %83,7 doğruluğa ulaştım. Rastgele yönlendirme aynı oranda %75,4'te kalıyor.

![Doğruluk ve bulut kullanımı](../results/accuracy_vs_cloud_rate.png)

## Gizlilik güvenden ayrı bir kapı olmalı

Test metinlerinin 204'üne sentetik TC kimlik numarası, IBAN, telefon ya da e-posta yerleştirdim. Gizlilik politikası olmadan yönlendirici bunların 53'ünü buluta gönderdi.

Politikayı güven puanından bağımsız kurdum: karar yalnızca metne bakılarak veriliyor. Hassas veri varsa ve yerel model emin değilse, sistem cevap vermeyip isteği insana devrediyor. Bu düzende sızıntı sıfıra indi; bedeli isteklerin %5,3'ünün cevapsız kalması oldu. Kullandığım dedektör yalnızca bu dört kimlik türünü tanıyor, isim ve adresleri yakalamıyor.

## Peki ucuz mu?

Bulut kalitesinin en fazla bir puan altını hedefleyen ayarda sistem isteklerin %41'ini buluta gönderdi ve %84,4 doğruluğa ulaştı. API faturası %58, elektrik dahil toplam maliyet %47 düştü.

Donanımı hesaba katınca tablo değişiyor. Bu iş için 600 dolarlık bir makine alırsanız, en ucuz API fiyatlarında kendini ödemesi için ayda yaklaşık 1,16 milyon istek gerekiyor. O makine ölçtüğüm hızda ayda 0,63 milyon istek işleyebiliyor. Daha pahalı modellere karşı hesap tutuyor, en ucuzlarına karşı tutmuyor. Orada geriye iki gerekçe kalıyor: makineye zaten sahip olmak ya da veriyi dışarı çıkarmamak.

Gecikme de iyileşmedi. Buluta giden her istek önce yerel modeli bekliyor.

## Sınırlar

Tek veri seti, tek görev türü ve gerçek API yerine yerelde çalışan bir vekil model kullandım. Bir sonraki adım aynı protokolü gerçek bir bulut modeline karşı koşmak.

Kod, testler ve bütün sonuçlar: https://github.com/harunnkayaa/turkish-adaptive-llm-cascade
