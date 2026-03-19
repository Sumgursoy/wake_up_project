Proje Adımları: "Hey Pakize" Uyandırma Sistemi
Bu projenin amacı, araç içi sesli asistanların otomatik olarak açılmasını sağlayan bir uyandırma sistemi tasarlamaktır.  Projenin aşamaları aşağıda verilmiştir. 

1.	Wake Word kelimeleri ile Veri Seti Hazırlama ve Ön İşlem

Optimal bir Wake Word (Uyandırma Kelimesi) projesinde örnek sayısı:
1. Pozitif Veri Seti (“Hey Pakize”)
Her öğrenci en az bir kez kayıt yaparsa tüm DL projesi yapan öğrenci sayısı kadar kayıt oluşacaktır.  Bu kayıtlar,  Veri Artırma (Data Augmentation) veya TTS sistemleri ile çoğaltılarak arttırılabilir. Yine bazı ses örneklerini arka planda müzik varken veya klima açıkken alabilirsiniz.
Veri Arttırma Yöntemleri: Orijinal kayıtlara düşük düzeyde(%2-%5) beyaz gürültü ekleyerek, ses perdesini (pitch) hafif değiştirerek veya hızı %0.9 - %1.1 arasında oynatarak her kayıttan 5-10 farklı varyasyon türetebilirsiniz.
2. Negatif Veri Seti 
Modelin sadece "Hey Pakize"yi tanıması yetmez, "Hey Pakize" demediğinizde susması daha kritiktir. Buna "False Positive" (hatalı tetiklenme) önleme denir.  Pozitif örnek sayısının en az 2 veya 3 katı kadar negatif örnek olursa model gereksiz alarm vermez. (Sessiz oda gürültüsü, 
Klima, fan veya dışarıdan gelen korna sesleri,  "Hey" ile başlayan ama "Pakize" ile bitmeyen kelimeler (Örn: "Hey Pazar", "Hey Paket"). Buna "Hard Negatives" denir.
Bu veriseti tüm Derin Öğrenme dersi alan 1. Öğretim 2. Öğretim ve İngilizce grupları olarak tek bir veriseti olarak oluşturulacaktır. https://drive.google.com/drive/folders/1hdSCkkgh81EWqtjK6-EOgWO2qB35oESO?usp=sharing (data klasöründe bulunuyor.)
 Bu ses kayıtları en geç 10 Mart 2026 23:59’da Drive Klasöründe tamamlanmalıdır. Bu tarihe kadar ses kaydını klasöre atmayanların 1. Proje toplam notundan (-20) düşecektir.
!Proje teslim dosyaları içerisine bu veriseti eklenmeyecektir. 

2.	MFCC ile Sesin "Parmak İzini" Çıkarmak (Feature Extraction) ve Veri Setini Hazırlama (CSV Oluşturma)
Kaydettiğiniz tüm sesler için MFCC katsayılarını elde ederek bir veri tabanı oluşturunuz. Her bir satır bir ses kaydını, sütunlar ise MFCC değerlerini temsil etsin.
Dosya Adı	MFCC_1	MFCC_2	...	Etiket (Label)
ogrenci1_pakize.wav	-234.5	120.2	...	1 (Pozitif)
kapi_sesi.wav	-450.1	50.4	...	0	(Negatif)
________________________________________
Makine öğrenmesi modelleri ham ses dosyasını (dalga formunu) doğrudan anlayamaz.  Anlasa bile sistem için büyük bir yük oluşturur. 44KHz ile örneklenmiş bir 1 sn’lik bir sesin girdi sayısı 44 bin demektir. Bu sebeple ses verisinden aynı sesi tam olarak ifade eden en az sayıda bilgi(information) çıkarırız.  İşte sesi anlamlı sayısal verilere dönüştürmemiz için MFCC (Mel-Frequency Cepstral Coefficients) katsayılarını kullanırız.
MFCC: İnsan kulağının sesi algılama biçimini taklit eder ve 13 veya 20 adet sayısal değer üretilir. Bu katsayılara kısaca ses öznitelikleri denilir. Yani sizin “Hey Pakize” yi kimden gelirse gelsin aynı kelimeler olarak algılama sebebiniz bu öznitelikler olup, kişiler farklı olsa da bu öznitelikler biribirine benzerdir. Oysa negaitf örnekler farklıdır.  Bunu net olarak görebilmeniz için önce “Hey Pakize” sesleriniz, sonra negatif sesleriniz için MFCC değerlerini üretip, MFCC değerlerini bir tablo (CSV) olarak elde ettikten sonra, t-SNE ile görselleştirebilirsiniz. Bu şekilde aslında sizin verilerin birbirinden farklılığını da görmüş olursunuz. 
Burda en önemli husus ise, tüm seslerin aynı boyuta getirilmesidir.  Çünkü SVM sabit uzunlukta girdi bekler. 120 öğrencinin kaydı farklı saniyelerde olabilir (biri hızlı, biri yavaş söyler). Bunu aşmak için:
Tüm kayıtları eşit süreye (saniye veya örnek sayısı) sabitleyin.
Kısa kalan kayıtların sonuna "sıfır" ekleyin (padding).
Uzun olanları kesin (cropping).
Bu CSV dosyası her grup tarafından bireysel olarak hazırlanmalıdır. Ancak gruplar isterlerse kendi aralarında paylaşabilir. Bu CSV dosyası proje teslim dosyası içerisinde tüm gruplar tarafından Ödev gönderden gönderilecektir. 
3.	Makine öğrenmesi Modelini Eğitme
SVM modeli kullanabilirsiniz. Yada tüm modellerde denemeler yapıp en iyi ML modeli seçebilirsiniz. 
SVM, bu sayısal verileri bir uzayda noktalar olarak işaretler ve "Pakize" diyenler ile "Diğer Sesler" arasına en geniş karar sınırını (hyperplane) çizer.
Her grup kendi özgün modelini üretecektir. Paylaşmak kopya olarak değerlendirilecektir. 
4.	 Canlı Tahmin (Real-Time Inference)
Sistem çalışırken mikrofon sürekli 1 saniyelik(veya Hey Pakize ortalama süresi kadar) ses parçaları alır. Bu parçaların anlık MFCC'si çıkarılır ve eğitilen modele "Bu nedir?" diye sorulur.
