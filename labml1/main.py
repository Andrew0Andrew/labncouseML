import pandas as pd

pd.set_option("display.precision", 2)

data = pd.read_csv('titanic_train.csv', index_col='PassengerId')


def age_category(age):
    if age < 30:
        return 1
    elif age < 55:
        return 2
    elif age >= 55:
        return 3


data['Age_category'] = data['Age'].apply(age_category)




#Задание 1
sex_counts = data['Sex'].value_counts()
print(f"Мужчин: {sex_counts['male']}")
print(f"Женщин: {sex_counts['female']}")

#Задание 2
print('zadanie 2')
print(data['Pclass'].value_counts())
print(pd.crosstab(data['Sex'], data['Pclass']))

#Задание 3
print(f"Медиана: {data['Fare'].median():.2f}")
print(f"Стандартное отклонение: {data['Fare'].std():.2f}")

#Задание 4
print('zadanie 4')
print(data.groupby('Survived')['Age'].mean())

#Задание 5
print('zadanie 5')
young = data[data['Age'] < 30]['Survived'].mean()
old = data[data['Age'] > 60]['Survived'].mean()
print(f'Молодые: {young:.1%}')
print(f'Пожилые: {old:.1%}')

#Задание 6
print('zadanie 6')
survival_by_sex = data.groupby('Sex')['Survived'].mean()
print(f"Мужчины: {survival_by_sex['male']:.1%}")
print(f"Женщины: {survival_by_sex['female']:.1%}")

#Задание 7
first_names = data[data['Sex'] == 'male']['Name'].apply(lambda name: name.split(', ')[1].split()[1])
name_counts = first_names.value_counts()
print('Топ-5 имён:')
print(name_counts.head().to_string())
print(f'\nСамое популярное: {name_counts.idxmax()}')

# Задание 8
print('По классу и полу:')
print(data.groupby(['Pclass', 'Sex'])['Age'].mean().unstack())
print()
print('По классу:')
print(data.groupby('Pclass')['Age'].mean().to_string())