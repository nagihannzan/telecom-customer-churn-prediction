import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
customers = [
    {"customer_id": "C001", "gender": "Female", "senior_citizen": 0, "partner": "Yes", "dependents": "No", "tenure": 1,  "monthly_charges": 29.85, "total_charges": None,   "contract": "Month-to-month", "internet_service": "DSL",         "payment_method": "Electronic check", "support_calls_last_3m": 3, "city_tier": "A", "churn": 1},
    {"customer_id": "C002", "gender": "Male",   "senior_citizen": 0, "partner": "No",  "dependents": "No", "tenure": 34, "monthly_charges": 56.95, "total_charges": 1889.5, "contract": "One year",        "internet_service": "Fiber optic", "payment_method": "Mailed check",     "support_calls_last_3m": 1, "city_tier": "B", "churn": 0},
    {"customer_id": "C003", "gender": "Male",   "senior_citizen": 0, "partner": "No",  "dependents": "No", "tenure": 2,  "monthly_charges": 53.85, "total_charges": 108.15, "contract": "Month-to-month", "internet_service": "DSL",         "payment_method": "Mailed check",     "support_calls_last_3m": 2, "city_tier": "B", "churn": 1},
    {"customer_id": "C004", "gender": "Male",   "senior_citizen": 0, "partner": "No",  "dependents": "No", "tenure": 45, "monthly_charges": 42.30, "total_charges": 1840.75,"contract": "One year",        "internet_service": "No",          "payment_method": "Bank transfer",    "support_calls_last_3m": 0, "city_tier": "C", "churn": 0},
    {"customer_id": "C005", "gender": "Female", "senior_citizen": 1, "partner": "No",  "dependents": "No", "tenure": 2,  "monthly_charges": 70.70, "total_charges": 151.65, "contract": "Month-to-month", "internet_service": "Fiber optic", "payment_method": "Electronic check", "support_calls_last_3m": 4, "city_tier": "A", "churn": 1},
    {"customer_id": "C006", "gender": "Female", "senior_citizen": 1, "partner": "No",  "dependents": "No", "tenure": 8,  "monthly_charges": 99.65, "total_charges": 820.5,  "contract": "Month-to-month", "internet_service": "Fiber optic", "payment_method": "Credit card",      "support_calls_last_3m": 5, "city_tier": "A", "churn": 1},
    {"customer_id": "C007", "gender": "Male",   "senior_citizen": 0, "partner": "No",  "dependents": "Yes","tenure": 22, "monthly_charges": 89.10, "total_charges": 1949.4, "contract": "One year",        "internet_service": "Fiber optic", "payment_method": "Bank transfer",    "support_calls_last_3m": 1, "city_tier": "B", "churn": 0},
    {"customer_id": "C008", "gender": "Female", "senior_citizen": 0, "partner": "Yes", "dependents": "Yes","tenure": 10, "monthly_charges": 29.75, "total_charges": 301.9,  "contract": "Month-to-month", "internet_service": "DSL",         "payment_method": "Credit card",      "support_calls_last_3m": 2, "city_tier": "C", "churn": 0},
    {"customer_id": "C009", "gender": "Female", "senior_citizen": 0, "partner": "Yes", "dependents": "No", "tenure": 28, "monthly_charges": 104.80,"total_charges": 3046.05,"contract": "One year",        "internet_service": "Fiber optic", "payment_method": "Bank transfer",    "support_calls_last_3m": 1, "city_tier": "A", "churn": 0},
    {"customer_id": "C010", "gender": "Male",   "senior_citizen": 1, "partner": "No",  "dependents": "No", "tenure": 62, "monthly_charges": 56.15, "total_charges": 3487.95,"contract": "Two year",        "internet_service": "DSL",         "payment_method": "Credit card",      "support_calls_last_3m": 0, "city_tier": "B", "churn": 0},
    {"customer_id": "C011", "gender": "Male",   "senior_citizen": 0, "partner": "Yes", "dependents": "Yes","tenure": 5,  "monthly_charges": 85.50, "total_charges": None,   "contract": "Month-to-month", "internet_service": "Fiber optic", "payment_method": "Electronic check", "support_calls_last_3m": 4, "city_tier": "A", "churn": 1},
    {"customer_id": "C012", "gender": "Female", "senior_citizen": 0, "partner": "Yes", "dependents": "Yes","tenure": 69, "monthly_charges": 24.80, "total_charges": 1710.9, "contract": "Two year",        "internet_service": "No",          "payment_method": "Bank transfer",    "support_calls_last_3m": 0, "city_tier": "C", "churn": 0},
    {"customer_id": "C013", "gender": None,      "senior_citizen": 0, "partner": "No",  "dependents": "No", "tenure": 11, "monthly_charges": 75.35, "total_charges": 835.7,  "contract": "Month-to-month", "internet_service": "Fiber optic", "payment_method": "Electronic check", "support_calls_last_3m": 3, "city_tier": "B", "churn": 1},
    {"customer_id": "C014", "gender": "Female", "senior_citizen": 0, "partner": "Yes", "dependents": "No", "tenure": 37, "monthly_charges": 61.20, "total_charges": 2317.1, "contract": "One year",        "internet_service": "DSL",         "payment_method": "Credit card",      "support_calls_last_3m": 1, "city_tier": "B", "churn": 0},
    {"customer_id": "C015", "gender": "Male",   "senior_citizen": 1, "partner": "No",  "dependents": "No", "tenure": 3,  "monthly_charges": 95.05, "total_charges": 286.8,  "contract": "Month-to-month", "internet_service": "Fiber optic", "payment_method": "Electronic check", "support_calls_last_3m": 5, "city_tier": "A", "churn": 1},
    {"customer_id": "C016", "gender": "Female", "senior_citizen": 0, "partner": "Yes", "dependents": "Yes","tenure": 52, "monthly_charges": 19.95, "total_charges": 1036.8, "contract": "Two year",        "internet_service": "No",          "payment_method": "Mailed check",     "support_calls_last_3m": 0, "city_tier": "C", "churn": 0},
    {"customer_id": "C017", "gender": "Male",   "senior_citizen": 0, "partner": "Yes", "dependents": "No", "tenure": 17, "monthly_charges": 68.40, "total_charges": 1120.95,"contract": "Month-to-month", "internet_service": "DSL",         "payment_method": "Bank transfer",    "support_calls_last_3m": 2, "city_tier": "B", "churn": 0},
    {"customer_id": "C018", "gender": "Female", "senior_citizen": 0, "partner": "No",  "dependents": "No", "tenure": 1,  "monthly_charges": 89.90, "total_charges": 89.9,   "contract": "Month-to-month", "internet_service": "Fiber optic", "payment_method": "Electronic check", "support_calls_last_3m": 4, "city_tier": None, "churn": 1},
    {"customer_id": "C019", "gender": "Female", "senior_citizen": 0, "partner": "Yes", "dependents": "Yes","tenure": 72, "monthly_charges": 109.10,"total_charges": 7845.25,"contract": "Two year",        "internet_service": "Fiber optic", "payment_method": "Credit card",      "support_calls_last_3m": 0, "city_tier": "A", "churn": 0},
    {"customer_id": "C020", "gender": "Male",   "senior_citizen": 0, "partner": "No",  "dependents": "No", "tenure": 7,  "monthly_charges": 50.60, "total_charges": 350.4,  "contract": "Month-to-month", "internet_service": "DSL",         "payment_method": "Mailed check",     "support_calls_last_3m": 3, "city_tier": "C", "churn": 1}
]
df = pd.DataFrame(customers, columns = ["customer_id","gender", "senior_citizen", "partner", "dependents", "tenure","monthly_charges", "total_charges", "contract", "internet_service", "payment_method", "support_calls_last_3m", "city_tier", "churn"])
X = df.drop(columns = ["customer_id", "churn"])
y = df["churn"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size = 0.20, random_state = 42, stratify = y)
print(df.shape)
print(df.info())
print(df.columns)
eksik_degerler = df.isnull().sum()
oranlar = eksik_degerler/len(df)
eksik_degerler_df = pd.DataFrame({"Eksik Değer Sayısı": eksik_degerler, "Oran(%)": oranlar})
print(eksik_degerler_df)
sayisal = df[["senior_citizen", "tenure", "monthly_charges", "total_charges", "support_calls_last_3m"]]
kategorik = df[["gender", "partner", "dependents", "contract", "internet_service", "payment_method", "city_tier"]]
onisleme = ColumnTransformer([
    ("say", Pipeline([
        ("doldur", SimpleImputer(strategy = "median")),
        ("olcekle", StandardScaler()),
    ]), sayisal.columns),
    ("kat", Pipeline([
        ("doldur", SimpleImputer(strategy = "most_frequent")),
        ("kodla", OneHotEncoder(handle_unknown = "ignore")),
    ]), kategorik.columns)
])
tam = Pipeline([
    ("onisleme", onisleme),
    ("model", LogisticRegression(max_iter = 1000)),
])
tam.fit(X_tr, y_tr)
print(tam.score(X_te, y_te))
print("Train Accuracy:", tam.score(X_tr, y_tr))
print("Test Accuracy:", tam.score(X_te, y_te))

skorlar = cross_val_score(tam, X, y, cv = 5, scoring = "roc_auc")
print("Cross Validation Skorları:", skorlar)
print("Ortalama Skor:", skorlar.mean())
y_pred = tam.predict(X_te)
print(classification_report(y_te, y_pred))


print("\n========== SONUÇ YORUMLAMA ==========")

# 1. Eksik değer analizi
toplam_eksik = df.isnull().sum().sum()

if toplam_eksik > 0:
    print(f"Veri setinde toplam {toplam_eksik} eksik değer bulunmaktadır.")
    print("Eksik değerler modelin eğitimini olumsuz etkileyebileceğinden SimpleImputer kullanılarak doldurulmuştur.")
else:
    print("Veri setinde eksik değer bulunmamaktadır.")

# 2. Kategorik değişkenler
print("\nKategorik değişkenler OneHotEncoder ile sayısal verilere dönüştürülmüştür.")
print("Çünkü makine öğrenmesi modelleri kategorik metinleri doğrudan işleyemez.")

# 3. Ölçekleme
print("\nSayısal değişkenlere StandardScaler uygulanmıştır.")
print("Böylece farklı ölçeklerdeki değişkenlerin model üzerindeki etkisi dengelenmiştir.")

# 4. Pipeline
print("\nPipeline kullanılarak veri ön işleme ve model eğitimi tek bir akışta birleştirilmiştir.")
print("Bu yaklaşım kod tekrarını azaltır ve veri sızıntısı riskini önlemeye yardımcı olur.")

# 5. Model performansı
test_skoru = tam.score(X_te, y_te)
cv_ortalama = skorlar.mean()

print("\nTest Accuracy:", test_skoru)
print("Cross Validation ROC-AUC:", cv_ortalama)

if abs(test_skoru - cv_ortalama) > 0.10:
    print("Test skoru ile Cross Validation ortalaması arasında belirgin fark vardır.")
    print("Bu durum model performansının veri bölünmesine göre değişebildiğini gösterebilir.")
else:
    print("Test skoru ile Cross Validation ortalaması arasında belirgin fark bulunmamaktadır.")

print("\n=====================================")

#DEGERLENDIRME

print("\n========== KISA İŞ ANALİZİ ==========")

print("""
1. Bu çalışma bir makine öğrenmesi problemidir çünkü müşterilerin
   ayrılma (churn) durumunu geçmiş müşteri verilerinden tahmin etmeyi amaçlar.

2. Müşteri davranışları, sözleşme türleri, ödeme yöntemleri ve destek
   talepleri arasındaki karmaşık ilişkileri yalnızca sabit kurallarla
   doğru şekilde belirlemek zordur. Model bu ilişkileri verilerden öğrenir.

3. Makine öğrenmesi modeli, ayrılma ihtimali yüksek müşterileri
   önceden belirleyerek müşteri elde tutma ekibine yardımcı olabilir.

4. Ekip, riskli müşterilere özel kampanyalar, indirimler ve
   müşteri memnuniyetini artırıcı çalışmalar sunabilir.

5. Üretim ortamına geçmeden önce daha büyük ve güncel verilerle
   model eğitilmeli, performans testleri yapılmalı ve model doğrulanmalıdır.

6. Ayrıca modelin gerçek müşteri verileriyle test edilmesi,
   veri güvenliğinin sağlanması, modelin izlenmesi ve düzenli
   olarak güncellenmesi gerekir.
""")

print("====================================")
