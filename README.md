# Variant 3

## Команды запуска
### Гомогенизация ячейки:

sfepy-run --app=homogen v3_homogen.py

### C другими размерами ячейки:

sfepy-run --app=homogen v3_homogen.py -d "a=1.0,r1=0.35,b=0.32"

### Сплошная пластина:

sfepy-run v3_plate.py -d "omega=0.4"
sfepy-run v3_plate.py -d "omega=0.4,homogenized=True"

### Пластина с круглой полостью S_5:

sfepy-run v3_plate.py -d "omega=0.4,with_cavity=True,cavity_r=0.75"
sfepy-run v3_plate.py -d "omega=0.4,with_cavity=True,cavity_r=0.75,homogenized=True"
