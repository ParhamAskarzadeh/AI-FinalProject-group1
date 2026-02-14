# گزارش فاز اول – تحلیل و طراحی (Titanic Survival Prediction)

## عنوان پروژه
پیش‌بینی زنده‌ماندن مسافران کشتی Titanic

## انتخاب مسیر
Classic Machine Learning (Tabular Classification)

## تعریف مسئله (قابل اندازه‌گیری)
هدف: پیش‌بینی متغیر `Survived` با معیارهای Accuracy و F1.  
حداقل هدف baseline: Accuracy ≥ 0.75 و F1 ≥ 0.75.

## معرفی دیتاست
- منبع: دیتاست عمومی Titanic (Data Science Dojo)
- تعداد نمونه: 891
- نوع داده: Tabular
- چالش‌ها: مقادیر گمشده، ویژگی‌های categorical، عدم‌توازن نسبی کلاس‌ها

## EDA (حداقل ۶ نمودار)
نمونه نمودارهای الزامی:
- توزیع Survived
- Sex vs Survived
- Pclass vs Survived
- Age distribution
- Fare distribution
- Missing values heatmap
- Correlation heatmap

## پیش‌پردازش
- Missing values: median (عدد)، most‑frequent (دسته‌ای)
- Encoding: One‑Hot
- Scaling: StandardScaler
- Feature Engineering: Title, FamilySize, IsAlone, HasCabin

## مدل پایه
Logistic Regression  

## پلن آزمایش‌ها
- مدل‌ها: Logistic Regression, SVM, KNN, Random Forest, XGBoost
- ابرپارامترها: نمونه (RF: n_estimators, max_depth, min_samples_split, min_samples_leaf)
- معیارها: Accuracy, Precision, Recall, F1, ROC-AUC, Log Loss
- ذخیره نتایج: `results/` و متریک‌ها در CSV

## منابع
- Titanic Dataset (Data Science Dojo)
