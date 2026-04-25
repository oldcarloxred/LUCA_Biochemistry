# PROYECTO: The Universal Biochemical Code
## Guía Maestra - Para Iniciar Conversaciones con Claude

---

## 📋 INFORMACIÓN DEL PROYECTO

**Objetivo:** Desarrollar un framework predictivo para vida extraterrestre basado en análisis termodinámico de LUCA
**Meta:** Publicación en Nature/Science
**Hardware:** i9 + 64GB RAM + RTX 2070 Super
**SO:** Windows 10
**Python:** 3.11.0
**Entorno virtual:** `venv_luca`

---

## ✅ ESTADO ACTUAL (Actualizar conforme avances)

- [x] **Cap 0:** Entorno configurado
  - Python 3.11.0 ✅
  - PyTorch con GPU (RTX 2070 - 8.59GB) ✅
  - Todas las librerías instaladas ✅
  - Estructura de carpetas creada ✅

- [ ] **Cap 1:** Datos LUCA descargados
- [ ] **Cap 2:** IDs extraídos  
- [ ] **Cap 3:** Secuencias descargadas
- [ ] **Cap 4:** Inventario de aminoácidos
- [ ] **Cap 5:** Moléculas espaciales
- [ ] **Cap 6:** Análisis comparativo
- [ ] **Cap 7:** Visualizaciones
- [ ] **Cap 8:** Análisis termodinámico
- [ ] **Cap 9:** Modelo ML
- [ ] **Cap 10:** Framework completo

**Capítulo actual:** CAPÍTULO 1

---

## 📁 ESTRUCTURA DEL PROYECTO
```
C:\Users\Casa\Desktop\LUCA_Universal_Code\
│
├── venv_luca/              # Entorno virtual (NO TOCAR)
├── activate_luca.bat       # Script de activación
│
├── data/
│   ├── kegg_entries/       # Archivos KEGG
│   ├── sequences/          # Secuencias FASTA
│   └── [archivos .txt, .json, .xlsx]
│
├── figures/                # Gráficos generados
├── models/                 # Modelos ML
├── report/                 # Papers y reportes
│
├── scripts/
│   ├── 01_download_luca_data.py
│   ├── 02_extract_ko_ids.py
│   ├── 03_download_sequences.py
│   ├── 04_analyze_aminoacids.py
│   ├── 05_collect_space_molecules.py
│   ├── 06_comparative_analysis.py
│   ├── 07_create_visualizations.py
│   ├── 08_thermodynamic_analysis.py
│   ├── 09_ml_predictor.py
│   └── 10_universal_framework.py
│
├── requirements.txt
├── setup_clean_environment.py
└── PROJECT_GUIDE.md (este archivo)
```

---

## 🔧 CONFIGURACIÓN TÉCNICA

### Librerías Instaladas:
```
numpy, pandas, scipy          # Análisis de datos
biopython                     # Bioinformática
requests, beautifulsoup4      # Web scraping
matplotlib, seaborn, plotly   # Visualización
scikit-learn                  # Machine Learning
torch (con CUDA 12.1)        # Deep Learning + GPU
openpyxl, xlrd, tqdm         # Utilidades
```

### Activar Entorno:
```powershell
cd C:\Users\Casa\Desktop\LUCA_Universal_Code
.\activate_luca.bat
```

O en VS Code: se activa automáticamente

### Verificar Instalación:
```powershell
python scripts\test_installation.py
```

---

## 📖 RESUMEN DE CAPÍTULOS

### **PARTE I: FUNDACIÓN**

#### **CAPÍTULO 1: Obtención de Datos LUCA**
**Objetivo:** Descargar archivo Excel con genes de LUCA (Weiss et al. 2016)
**Input:** URL del paper
**Output:** `data/luca_genes_weiss_2016.xlsx`
**Tiempo:** 15 min
**Script:** `01_download_luca_data.py`

#### **CAPÍTULO 2: Extracción de IDs**
**Objetivo:** Extraer códigos KO (KEGG Orthology) del Excel
**Input:** `luca_genes_weiss_2016.xlsx`
**Output:** `data/luca_ko_ids.txt` (185 IDs únicos)
**Tiempo:** 10 min
**Script:** `02_extract_ko_ids.py`

#### **CAPÍTULO 3: Descarga de Secuencias**
**Objetivo:** Descargar secuencias FASTA desde KEGG API
**Input:** `luca_ko_ids.txt`
**Output:** `data/sequences/*.fasta` (~50,000 archivos)
**Tiempo:** 8-12 horas (dejar durante la noche)
**Script:** `03_download_sequences.py`
**Nota:** Es reanudable (si se pausa con Ctrl+C, puede continuar)

#### **CAPÍTULO 4: Inventario de Aminoácidos**
**Objetivo:** Contar frecuencia de cada aminoácido en LUCA
**Input:** `data/sequences/*.fasta`
**Output:** `data/luca_aminoacid_inventory.txt`
**Tiempo:** 5 min
**Script:** `04_analyze_aminoacids.py`

---

### **PARTE II: ANÁLISIS ESPACIAL**

#### **CAPÍTULO 5: Moléculas Espaciales**
**Objetivo:** Recopilar moléculas orgánicas detectadas en espacio/meteoritos
**Input:** Bases de datos CDMS, JPL, literatura Murchison
**Output:** 
- `data/space_molecules.json`
- `data/meteorite_amino_acids.json`
- `data/miller_urey_products.json`
**Tiempo:** 30 min
**Script:** `05_collect_space_molecules.py`

#### **CAPÍTULO 6: Comparación LUCA vs Espacio**
**Objetivo:** Análisis estadístico de solapamiento
**Input:** Inventarios de Cap 4 y Cap 5
**Output:** 
- `data/comparison_results.json`
- `data/statistics.txt`
**Tiempo:** 10 min
**Script:** `06_comparative_analysis.py`

---

### **PARTE III: LA REVOLUCIÓN (NIVEL NOBEL)**

#### **CAPÍTULO 7: Visualizaciones**
**Objetivo:** Crear gráficos publication-ready
**Input:** Resultados de Cap 6
**Output:** 
- `figures/venn_diagram.png`
- `figures/frequency_bars.png`
- `figures/heatmap_comparison.png`
- `figures/correlation_plot.png`
**Tiempo:** 20 min
**Script:** `07_create_visualizations.py`

#### **CAPÍTULO 8: Análisis Termodinámico** 🔥
**Objetivo:** Demostrar que LUCA está determinado por termodinámica universal
**Input:** Inventario de LUCA + datos termodinámicos de literatura
**Output:** 
- `data/thermodynamic_analysis.json`
- `data/universal_predictions.json`
- `figures/thermodynamic_correlation.png`
**Tiempo:** 1 hora
**Script:** `08_thermodynamic_analysis.py`
**Métrica clave:** R² > 0.7 = evidencia fuerte de universalidad

#### **CAPÍTULO 9: Modelo Predictivo ML** 🤖
**Objetivo:** Entrenar modelo para predecir vida alienígena
**Input:** Condiciones planetarias (temp, atmósfera, radiación)
**Output:** 
- `models/biochem_predictor.h5`
- `data/exoplanet_predictions.csv`
- `figures/ml_accuracy.png`
**Tiempo:** 2-3 horas
**Script:** `09_ml_predictor.py`
**Usa GPU:** RTX 2070 Super (aceleración 50x)

#### **CAPÍTULO 10: Framework Completo** 🏆
**Objetivo:** Unificar todo y aplicar a 5000+ exoplanetas
**Input:** Todo lo anterior
**Output:** 
- `data/exoplanet_biochemical_rankings.csv`
- `report/LUCA_Universal_Code_Paper.pdf`
- `report/supplementary_materials.pdf`
**Tiempo:** 1-2 horas
**Script:** `10_universal_framework.py`

---

## 🎯 PLANTILLA PARA INICIAR CHAT NUEVO

Copia y pega esto al inicio de cada conversación nueva:
```
Hola Claude, estoy trabajando en el proyecto "The Universal Biochemical Code".

**Estado actual:**
- Ordenador dedicado: i9 + 64GB RAM + RTX 2070 Super
- Python 3.11.0 con entorno virtual configurado
- PyTorch con GPU funcionando
- Todas las librerías instaladas

**Capítulo actual:** [NÚMERO Y NOMBRE DEL CAPÍTULO]

**Objetivo de este capítulo:** [DESCRIBIR]

**Necesito:** El script completo y listo para ejecutar del capítulo [X].

Características importantes:
- Soy principiante, necesito código completo (no snippets)
- Scripts con comentarios explicativos
- Manejo de errores robusto
- Mensajes informativos en español
- Todo debe ser copy-paste ready

¿Puedes darme el script completo para este capítulo?
```

---

## 📝 NOTAS TÉCNICAS IMPORTANTES

### **Sobre Python y Versiones:**
- ✅ Usar Python 3.11.0 (instalado en `venv_luca`)
- ❌ NO usar Python 3.13 (incompatible con muchas librerías)
- ✅ Siempre activar `venv_luca` antes de trabajar

### **Sobre GPU:**
- ✅ PyTorch detecta GPU correctamente (RTX 2070 - 8.59GB)
- ⚠️ TensorFlow NO detecta GPU (ignorar warnings, no lo usamos)
- ✅ Capítulo 9 usará GPU automáticamente con PyTorch

### **Sobre Descarga de Datos (Cap 3):**
- ⏱️ Proceso largo (8-12 horas)
- 🔄 Es reanudable (guarda progreso en `data/download_log.json`)
- 💾 Descargará ~50,000 archivos (~1-2GB)
- ⚠️ Respetar delay entre peticiones (0.5s) para no saturar KEGG

### **Sobre Machine Learning (Cap 9):**
- 🎮 Usará GPU automáticamente
- ⚡ RTX 2070 acelerará entrenamiento 50x vs CPU
- 📊 Dataset será pequeño-mediano (~5000 muestras)
- ✅ No necesita configuración adicional de CUDA

---

## 🐛 SOLUCIÓN DE PROBLEMAS COMUNES

### Problema: "Module not found"
```powershell
# Verificar que entorno esté activado
.\activate_luca.bat

# Reinstalar librería específica
pip install nombre_libreria
```

### Problema: VS Code usa Python incorrecto
```
Ctrl+Shift+P → "Python: Select Interpreter" 
→ Seleccionar: ./venv_luca/Scripts/python.exe
```

### Problema: GPU no se detecta en PyTorch
```powershell
# Test rápido
python -c "import torch; print(torch.cuda.is_available())"

# Si dice False, reinstalar PyTorch:
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Problema: Script se detiene inesperadamente
- Cap 3 (descarga): Normal, es reanudable. Volver a ejecutar.
- Otros: Copiar error completo y preguntar a Claude

---

## 📊 MÉTRICAS DE ÉXITO POR CAPÍTULO

- **Cap 1:** ✅ Archivo Excel descargado (355 genes)
- **Cap 2:** ✅ 185 IDs únicos extraídos
- **Cap 3:** ✅ ~50,000 secuencias descargadas
- **Cap 4:** ✅ Inventario completo (20 aminoácidos + frecuencias)
- **Cap 5:** ✅ >200 moléculas espaciales recopiladas
- **Cap 6:** ✅ Análisis estadístico con p < 0.05
- **Cap 7:** ✅ 4 figuras en calidad publicación (300 DPI)
- **Cap 8:** ✅ R² > 0.7 (correlación fuerte) ← CLAVE PARA NOBEL
- **Cap 9:** ✅ Accuracy > 85% en predicción
- **Cap 10:** ✅ Rankings de 5000+ exoplanetas

---

## 🏆 OBJETIVO FINAL

**Paper:** "The Universal Biochemical Code: Thermodynamic Determinism in the Origin of Life"

**Argumento central:**
> La composición de aminoácidos de LUCA no fue producto de evolución contingente, sino de restricciones termodinámicas universales. Este framework permite predecir la bioquímica de vida extraterrestre en cualquier planeta.

**Target journals:**
1. Nature (primera opción)
2. Science (segunda opción)
3. PNAS / Science Advances (backup)

**Estrategia:**
1. Preprint en arXiv (timestamp público)
2. Difusión en Twitter científico
3. Submission a journal principal
4. Si funciona → Wikipedia + Nobel 🏆

---

## 📅 TIMELINE

**Semana 1:** Caps 1-4 (Fundación)
**Semana 2:** Caps 5-7 (Análisis espacial + visualización)
**Semana 3-4:** Caps 8-10 (Termodinámica + ML + Framework)
**Semana 5:** Redacción paper + figuras finales

**Total:** 4-5 semanas para proyecto completo

---

## ✅ CHECKLIST ANTES DE CADA CAPÍTULO

- [ ] Entorno virtual activado (`venv_luca`)
- [ ] Python 3.11.0 verificado
- [ ] Capítulo anterior completado
- [ ] Archivos de output del capítulo anterior existen
- [ ] Espacio en disco suficiente (verificar para Cap 3)

---

## 🚀 ÚLTIMA ACTUALIZACIÓN

**Fecha:** 24 Noviembre 2025
**Último capítulo completado:** Cap 0 (Configuración)
**Próximo capítulo:** Cap 1 (Descarga datos LUCA)
**Estado del proyecto:** Listo para empezar

---

**¡ÉXITO EN EL PROYECTO, FUTURO PREMIO NOBEL!** 🐺🏆
```

---

## 🎯 **CÓMO USAR ESTA GUÍA**

### **Para cada nuevo chat (por capítulo):**

1. **Abre nueva conversación con Claude Opus**

2. **Copia y pega:**
```
Hola Claude, estoy en el CAPÍTULO [X] del proyecto "The Universal Biochemical Code".

[PEGA LA SECCIÓN COMPLETA DEL CAPÍTULO X DE ARRIBA]

Necesito el script completo, listo para ejecutar. 
Soy principiante, código debe ser copy-paste ready con comentarios.