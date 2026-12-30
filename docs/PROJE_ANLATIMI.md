# Türkçe Uyarlanabilir LLM Kaskadı: Proje Anlatımı

## Sorun

Bir şirket Türkçe metinleri otomatik sınıflandırmak istiyor. İki seçeneği var.
Dizüstü bilgisayarda çalışan küçük bir model çok ucuz, ama her dört
cevaptan birinde yanılıyor. Büyük bir bulut modeli daha isabetli, ama her çağrı
para tutuyor ve metni şirketin dışına çıkarıyor. Metinde bir müşterinin TC kimlik
numarası ya da IBAN'ı varsa, o metnin dışarı çıkmaması gerekiyor.

Bu proje şunu soruyor: küçük model hangi cevaplarında yanılacağını önceden
söyleyebilir mi? Söyleyebiliyorsa, yalnızca o istekleri buluta göndererek bulut
modelinin kalitesine, bulut faturasının küçük bir kısmıyla yaklaşabiliriz.

## Kurulum

**Veri.** TTC4900, yedi kategoride (siyaset, dünya, ekonomi, kültür, sağlık,
spor, teknoloji) 4.900 Türkçe haber metni. Önce birebir tekrar eden 361 kopyayı
attım; iki farklı etiketle geçen tek bir metni de tamamen çıkardım. Kalan 4.538
metni birbirine değmeyen üç parçaya böldüm:

* `fit` (900): hata tahmincisi burada eğitiliyor.
* `calib` (500): "ne zaman buluta gidilsin" eşiği burada seçiliyor.
* `test` (1.000): sonuçlar burada bir kez ölçülüyor. Test üzerinde hiçbir
  seçim yapılmıyor.

Veri setinin lisansı kartında "bilinmiyor" yazıyor. Bu yüzden veri depoya
konmuyor; kullanıcı kendisi indiriyor.

**Yerel model.** Qwen3.5-2B, 4-bit, Apple Silicon üzerinde MLX ile. Modelden
metin üretmesini istemiyorum. Cevabın yazılacağı konumda, "1"…"7" token'larına
verdiği olasılıkları okuyorum. Böylece her istek için yedi kategori üzerinde
tam bir olasılık dağılımı elde ediliyor: hangi kategoriyi seçtiği ve ne kadar
emin olduğu, tek bir ileri geçişte.

**Bulut modeli.** Makinede API anahtarı olmadığı için "bulut" rolünü yerelde
çalışan Qwen3.5-9B üstleniyor. Maliyeti `claude-haiku-5-5` liste fiyatıyla
hesaplanıyor. Bu bir yer tutucu: gerçek bir API'nin doğruluğu, gecikmesi ve
fiyatı farklı olur. Aynı deney `anthropic:` arka ucuyla gerçek Claude'a karşı
tekrar koşulabiliyor.

## Yönlendirme yöntemleri

Her yöntem her isteğe bir "risk" puanı veriyor; puanı eşiği aşan istek buluta
gidiyor.

* **A**: her şey yerelde. API ücreti yok, en düşük doğruluk.
* **B**: her şey bulutta. En yüksek doğruluk, en yüksek maliyet.
* **C**: rastgele. Aynı oranda isteği yazı-tura ile buluta gönderiyor.
  Bir yöntemin "bir şey bildiğini" ancak bunu geçerek gösterebilir.
* **D**: kalibre edilmemiş güven. Risk = 1 − en yüksek seçenek olasılığı.
* **E**: kalibre edilmiş hata olasılığı. `fit` üzerinde eğitilmiş küçük bir
  lojistik regresyon. En yüksek olasılık, ilk iki seçenek arasındaki fark,
  entropi, olasılığın ne kadarının geçerli seçeneklere düştüğü ve metin
  uzunluğuna bakıyor. Testten önce ana yöntem olarak sabitlendi.
* **E+**: E'ye ek olarak seçenek listesini **ters sırayla** ikinci kez soruyor.
  Model iki sırada farklı cevap veriyorsa, büyük ihtimalle tahmin ediyor.
  Bunun bedeli ikinci bir ileri geçiş.
* **E-izotonik** (karşılaştırma için): en yüksek olasılığa izotonik regresyon.
* **Oracle**: etiketleri bilen hayali yönlendirici. Yalnızca yerelin yanlış,
  bulutun doğru bildiği istekleri buluta gönderiyor. Ulaşılabilecek tavanı
  gösteriyor; gerçek bir yöntem değil.

## Gizlilik politikası

Politika metne bakıyor, güven puanına hiç bakmıyor. TC kimlik numarasını
(sağlama haneleriyle), IBAN'ı (mod-97 doğrulamasıyla), Türk cep telefonu
numarasını ve e-postayı yakalıyor. Karar yerel model çalışmadan önce veriliyor:
izin ver, maskele ya da reddet. Yönlendirici buluta gitmek istediğinde bu karara
uyuyor. Reddedilen istek ya insana devrediliyor (çekimser kalma) ya da yerel
cevapla dönüyor. Yani güven ne kadar düşük olursa olsun, hassas bir metin
dışarı çıkamıyor. Bu, hiç çağrı almaması gereken sahte bir bulut istemcisiyle
test ediliyor.

Stres testi için test kümesinin bir kopyasında satırların %20'sine (204 satır)
geçerli ama sentetik bir kimlik numarası, IBAN, telefon ya da e-posta yerleştirdim.
Dedektör bunların hepsini yakaladı ve temiz test metinlerinde hiç yanlış alarm
vermedi.

## Bulgular

### Yerel model ve hata tespiti (test, 1.000 metin)

Küçük model test metinlerinin %72,5'ini doğru sınıflandırdı; 9B "bulut"
modeli %84,8'ini. Aradaki 12 puanlık fark, yönlendirmenin kapatmaya çalıştığı
boşluk.

İlk şaşırtıcı sonuç: 2B modelin kendi güveni zaten dürüst. "Yüzde 70 eminim"
dediği cevapların yaklaşık yüzde 70'i doğru çıkıyor (ECE 0,034). Bu yüzden
üzerine eğittiğim lojistik regresyon (E) yeni bir şey öğrenemedi: hata tespit
gücü (AUROC) 0,78'den yalnızca 0,79'a çıktı.

Asıl sinyal başka yerden geldi. Seçenek listesini ters sırayla sorduğumda model
test metinlerinin %29'unda fikrini değiştirdi. Bu tutarsızlığı da kullanan E+,
hata tespitini 0,78'den 0,85'e çıkardı. Yani "bu cevaptan emin misin?" diye
modelin kendisine sormak yerine, aynı soruyu biraz farklı sorup cevabın
değişip değişmediğine bakmak çok daha bilgilendirici.

![güvenilirlik](../results/reliability.png)

### Yönlendirme sonuçları

![doğruluk ve bulut kullanımı](../results/accuracy_vs_cloud_rate.png)

İsteklerin yaklaşık %20'sini buluta gönderme bütçesiyle (eşik `calib`'de
seçildi, sonuç `test`'te):

| Yöntem | Doğruluk | Buluta giden |
|---|---|---|
| A: hepsi yerel | %72,5 | %0 |
| C: rastgele | %75,4 | %23,5 |
| D: ham güven | %80,7 | %23,8 |
| E: lojistik (tek geçiş) | %80,1 | %23,2 |
| E+: lojistik + sıra kontrolü | **%83,7** | %23,5 |
| Oracle | %89,7 | %23,5 |
| B: hepsi bulut | %84,8 | %100 |

Buradan çıkan dört ders var:

1. **Herhangi bir güven sinyali rastgeleden çok daha iyi.** D, rastgele
   yönlendirmeyi 5,9 puan geçiyor (%95 güven aralığı +3,9 ile +8,0).
2. **Önceden ana yöntem olarak seçtiğim E, D'yi geçemedi.** Fark −0,6 puan ve
   güven aralığı sıfırı içeriyor. Bunu olduğu gibi raporluyorum: model zaten
   kalibre olduğu için düzeltilecek bir şey kalmamıştı.
3. **Kalibrasyon kararı değiştirmiyor.** İzotonik regresyon, ham güveni sırasını
   bozmadan yeniden ölçekliyor. Bu yüzden her bütçede D ile tam olarak aynı
   istekleri buluta gönderiyor; grafikte iki eğri üst üste. Kalibrasyon,
   yönlendiricinin söylediği sayıları düzeltiyor, verdiği kararları değil.
4. **Sıra kontrolü gerçek kazancı getiriyor.** E+, E'ye göre 3,6 puan önde
   (güven aralığı +1,8 ile +5,5) ve Oracle'ın rastgeleye göre kazancının
   %58'ini yakalıyor; D bu oranda %37'de kalıyor. Bedeli ikinci bir yerel
   ileri geçiş: bu dizüstünde medyan gecikme 2,0 saniyeden 3,0 saniyeye çıkıyor.

Bir ilginç ayrıntı daha: 49 test metninde küçük model doğru, büyük model yanlış
bildi. Yani her şeyi buluta göndermek de hatasız değil. Hedef modunda
("buluttan en fazla 1 puan geride kal, en ucuz eşiği seç") E+, isteklerin
yalnızca %41'ini buluta göndererek %84,4 doğruluğa ulaştı; API faturası
%58, elektrik dahil toplam maliyet %47 düştü.

Son bir dürüstlük notu: tahminciler, yerelde tuttukları cevapların doğruluğunu
1,5–2,4 puan iyimser tahmin ediyor (örneğin E+ %87,4 dedi, gerçekleşen %85,5).
Bunun nedeni büyük ihtimalle `calib` kümesinin (%74,6) `test`ten (%72,5) biraz
daha kolay olması.

### Gizlilik senaryoları

Test kümesindeki 1.000 metnin 204'üne sentetik bir kimlik bilgisi
yerleştirildi. Aynı tahminci (E+) ve aynı eşikle, %20 bütçede:

| Yönlendirici | Doğruluk | Cevaplanan | Buluta giden | Buluta sızan kimlik |
|---|---|---|---|---|
| Politika yok | %83,7 | %100 | %23,7 | **53 istek** |
| Reddet → insana devret | %79,7 (cevaplananlarda %84,2) | %94,7 | %18,4 | 0 |
| Reddet → yerel cevabı ver | %81,0 | %100 | %18,4 | 0 |
| Maskele → bulut | %83,8 | %100 | %23,7 | 0 |

Politika olmadan, güvene göre yönlendiren bir sistem tam da emin olmadığı
hassas istekleri dışarı gönderiyor: burada 53 tane. Bunları reddetmenin bedeli
ya 2,7 puan doğruluk (yerel cevapla dönmek) ya da isteklerin %5,3'ünü insana
devretmek. Kimlik bilgisini maskeleyip göndermek bu görevde hiçbir şey
kaybettirmiyor, çünkü bir haberin konusu TC kimlik numarasına ya da IBAN'a
bağlı değil. Kimlik bilgisinin kendisine ihtiyaç duyan görevlerde maskeleme
bedava olmaz.

### Başarı kriterleri tuttu mu?

Hedefler proje önerisinde konmuştu. Her birini %95 güven aralığıyla yargıladım;
aralık hedefi içeriyorsa "belirsiz" dedim. Eşikler `calib`'de seçilen hedef modu
eşikleri.

| Kriter | Hedef | E | E+ |
|---|---|---|---|
| Doğruluk (buluta göre) | en fazla 2 puan kayıp | geçti, +0,5 | geçti, −0,4 |
| Macro-F1 (buluta göre) | en fazla 2 puan kayıp | geçti, +0,6 | geçti, −0,2 |
| Bulut isteğinde azalma | en az %30 | geçti, %46 | geçti, %59 |
| ECE düşüşü | ham güvene göre düşüş | **belirsiz**, 0,011 arttı | **belirsiz**, 0,002 arttı |
| Brier düşüşü | ham güvene göre düşüş | **belirsiz**, 0,001 düştü | geçti, 0,029 düştü |
| Toplam maliyet avantajı | en az %20 | geçti, %38 | geçti, %47 |
| Yetkisiz veri aktarımı | 0 | geçti | geçti |

ECE hipotezi doğrulanmadı. Ham güven zaten 0,034 ile iyi kalibreydi ve iki
tahminci de bunu düşüremedi. Bu tabloyu ilk değerlendirmeden sonra ekledim, ama
aynı kayıtlı tahminleri ve aynı eşikleri kullanıyor; hiçbir yönlendirme kararı
değişmedi.

Gecikmede kaskad kazandırmıyor. E+ için medyan 5,4 saniye, P95 14,2 saniye; her
şeyi büyük modele göndermek 4,3 ve 9,6 saniye. Çünkü buluta giden istek önce
yereldeki iki geçişi de bekliyor. Buradaki "bulut" aynı dizüstünde çalıştığı için
gerçek bir API'de sayılar farklı çıkar, ama bekleme sırası aynı kalır.

### Yerel model gerçekten ucuz mu?

Çalıştırması ucuz, sahip olması değil. %47'lik tasarruf yalnızca elektriği
sayıyor (varsayım: 20 W, kWh başına 0,15 $). Bu iş için 600 dolarlık ayrı bir
makine alınıp 36 aya yayılırsa, Haiku 5.5 fiyatında kendini ödemesi için ayda
yaklaşık 1,16 milyon istek gerekiyor. Makine ölçtüğüm hızda ayda ancak 0,63
milyon istek işleyebiliyor. Sonnet 5.6 fiyatında ise ayda 47 bin istek yetiyor.
Yani en ucuz API'lere karşı kaskadın gerekçesi ya elde zaten bulunan bir makine
ya da gizlilik.

Farklı fiyatları denemek için `results/simulator.html` dosyasını tarayıcıda aç.

## Sonuç

Küçük bir yerel model, bulut modelinin kalitesine yaklaşmak için tek başına
yeterli değil; ama hangi cevaplarına güvenilmeyeceğini söyleyebiliyor. Bu
projede en iyi işaret, modelin kendi olasılığından ya da onun üzerine
eğitilmiş bir kalibratörden değil, aynı soruyu iki kez farklı sırayla sorup
cevabın değişip değişmediğine bakmaktan geldi. Gizlilik ise güvenden ayrı bir
kapı olarak kalmalı: yönlendirici ne kadar akıllı olursa olsun, en çok
dışarı göndermek istediği istekler tam da emin olmadıklarıdır.

## Bu proje neyi göstermiyor

* Bulut katmanı gerçek bir API değil; yerelde çalışan daha büyük bir model.
* Tek veri seti, tek görev türü: yedi sınıflı haber sınıflandırması. Serbest
  metin üretimi bilerek kapsam dışında, çünkü doğruluğu başka bir modeli hakem
  yapmadan güvenilir şekilde ölçülemiyor.
* Etiketler olduğu gibi kabul edildi. Bazı kategoriler örtüşüyor (siyaset ile
  dünya, ekonomi ile siyaset); kalan hatanın bir kısmı etiket gürültüsü.
* Kişisel veri dedektörü yalnızca yapılandırılmış kimlik bilgilerini kapsıyor;
  isim, adres ya da serbest metin sağlık bilgisini yakalamıyor.
* Elektrik ve donanım fiyatları varsayım; ölçülen kısım yalnızca süreler.
* Gecikme ölçümleri pille ve Düşük Güç Modu'nda çalışan bir dizüstünden;
  yalnızca göreli karşılaştırma için.
* Hiçbir model eğitilmedi ya da ince ayar yapılmadı. Öğrenilen tek şey yerel
  modelin çıktılarının üzerindeki küçük tahminciler.
