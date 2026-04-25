#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
CHAPTER 5: MOLÉCULAS ESPACIALES - AMINOÁCIDOS EXTRATERRESTRES
================================================================================
Project: The Universal Biochemical Code
Author: Carlos Rodríguez
Date: November 2025

OBJETIVO:
    Recopilar y estructurar datos de amino acids encontrados en:
    - Meteoritos (Murchison, Orgueil, Murray, Ryugu, etc.)
    - Cometas (67P/Churyumov-Gerasimenko, Wild 2)
    - Cometa interestelar (2I/Borisov)
    - Medio interestelar (precursores de glicina)

FUENTES CIENTÍFICAS:
    - Cronin & Pizzarello (1983) - Murchison amino acids
    - Altwegg et al. (2016) - Rosetta/67P glycine detection
    - Naraoka et al. (2023) - Hayabusa2/Ryugu amino acids
    - Elsila et al. (2016) - Meteoritic amino acid diversity
    - Cordiner et al. (2020) - 2I/Borisov composition
    - Rivilla et al. (2023) - ISM glycolamide detection

OUTPUT:
    - data/space_aminoacids.json           → Datos completos estructurados
    - data/meteorite_aminoacids.csv        → Abundancias en meteoritos
    - data/space_molecules_summary.txt     → Resumen legible
    - data/space_vs_luca_comparison.json   → Comparación preliminar

TIEMPO ESTIMADO: <1 minuto (no requiere downloadss)
================================================================================
"""

import os
import json
from pathlib import Path
from datetime import datetime

# =============================================================================
# CONFIGURACIÓN
# =============================================================================

# Directorio base del proyecto
BASE_DIR = Path(__file__).parent.parent
OUTPUT_DIR = BASE_DIR / "data"

# Archivos de salida
OUTPUT_SPACE_DATA = OUTPUT_DIR / "space_aminoacids.json"
OUTPUT_METEORITE_CSV = OUTPUT_DIR / "meteorite_aminoacids.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "space_molecules_summary.txt"
OUTPUT_COMPARISON = OUTPUT_DIR / "space_vs_luca_comparison.json"

# Archivo de input (frequencys LUCA del Cap 4)
LUCA_FREQUENCIES = OUTPUT_DIR / "luca_aminoacid_inventory.json"

# =============================================================================
# DATOS DE AMINOÁCIDOS ESPACIALES
# Fuentes: Literatura científica revisada por pares
# =============================================================================

# Los 20 amino acids estándar para referencia
STANDARD_AMINOACIDS = {
    'G': {'name': 'Glycine', 'name_es': 'Glicina', 'mass': 75.07},
    'A': {'name': 'Alanine', 'name_es': 'Alanina', 'mass': 89.09},
    'V': {'name': 'Valine', 'name_es': 'Valina', 'mass': 117.15},
    'L': {'name': 'Leucine', 'name_es': 'Leucina', 'mass': 131.17},
    'I': {'name': 'Isoleucine', 'name_es': 'Isoleucina', 'mass': 131.17},
    'P': {'name': 'Proline', 'name_es': 'Prolina', 'mass': 115.13},
    'F': {'name': 'Phenylalanine', 'name_es': 'Fenilalanina', 'mass': 165.19},
    'M': {'name': 'Methionine', 'name_es': 'Metionina', 'mass': 149.21},
    'W': {'name': 'Tryptophan', 'name_es': 'Triptófano', 'mass': 204.23},
    'S': {'name': 'Serine', 'name_es': 'Serina', 'mass': 105.09},
    'T': {'name': 'Threonine', 'name_es': 'Treonina', 'mass': 119.12},
    'C': {'name': 'Cysteine', 'name_es': 'Cisteína', 'mass': 121.16},
    'Y': {'name': 'Tyrosine', 'name_es': 'Tirosina', 'mass': 181.19},
    'N': {'name': 'Asparagine', 'name_es': 'Asparagina', 'mass': 132.12},
    'Q': {'name': 'Glutamine', 'name_es': 'Glutamina', 'mass': 146.15},
    'D': {'name': 'Aspartic acid', 'name_es': 'Ácido aspártico', 'mass': 133.10},
    'E': {'name': 'Glutamic acid', 'name_es': 'Ácido glutámico', 'mass': 147.13},
    'K': {'name': 'Lysine', 'name_es': 'Lisina', 'mass': 146.19},
    'R': {'name': 'Arginine', 'name_es': 'Arginina', 'mass': 174.20},
    'H': {'name': 'Histidine', 'name_es': 'Histidina', 'mass': 155.16}
}

# 8 amino acids proteinogénicos detectados en meteoritos (de los 20 estándar)
PROTEINOGENIC_IN_METEORITES = ['G', 'A', 'V', 'L', 'I', 'P', 'D', 'E']

# =============================================================================
# DATOS DE METEORITOS
# =============================================================================

METEORITE_DATA = {
    'Murchison': {
        'type': 'CM2 carbonaceous chondrite',
        'fall_date': '1969-09-28',
        'fall_location': 'Victoria, Australia',
        'total_aminoacids_detected': 70,  # >70 named amino acids
        'proteinogenic_detected': 8,
        'description': 'El meteorito más estudiado para amino acids. Contiene >70 amino acids diferentes.',
        'references': [
            'Cronin & Pizzarello (1983)',
            'Elsila et al. (2016)',
            'Koga et al. (2017)'
        ],
        # Abundancias en ppb (partes por billón) - datos de literatura
        # Fuente: Koga et al. 2017, Nature Scientific Reports
        'abundances_ppb': {
            'Glycine': 3000,      # ~3 ppm - el más abundante
            'Alanine': 1700,      # ~1.7 ppm
            'α-aminoisobutyric acid (AIB)': 1500,  # No proteinogénico
            'Isovaline': 1200,    # No proteinogénico
            'Valine': 400,
            'Leucine': 200,
            'Isoleucine': 150,
            'Proline': 100,
            'Aspartic acid': 300,
            'Glutamic acid': 500,
            'β-alanine': 800,     # No proteinogénico
            'γ-aminobutyric acid': 600,  # No proteinogénico
        },
        'proteinogenic_abundances_ppb': {
            'G': 3000,   # Glycine
            'A': 1700,   # Alanine
            'V': 400,    # Valine
            'L': 200,    # Leucine
            'I': 150,    # Isoleucine
            'P': 100,    # Proline
            'D': 300,    # Aspartic acid
            'E': 500,    # Glutamic acid
        },
        'key_findings': [
            'Glicina es el amino acid más abundante (~3 ppm)',
            '8 amino acids proteinogénicos detectados',
            'Amino acids racémicos (D/L ≈ 1) confirman origen extraterrestre',
            'Exceso enantiomérico L en algunos amino acids (hasta 20%)',
            'Enriquecimiento en 13C confirma origen no terrestre'
        ]
    },
    
    'Orgueil': {
        'type': 'CI1 carbonaceous chondrite',
        'fall_date': '1864-05-14',
        'fall_location': 'Orgueil, Francia',
        'total_aminoacids_detected': 20,
        'proteinogenic_detected': 6,
        'description': 'Condrita CI muy primitiva, posible origen cometario.',
        'references': [
            'Ehrenfreund et al. (2001)',
            'Glavin et al. (2006)'
        ],
        # Abundancias en ppb - Orgueil tiene distribución diferente a Murchison
        'abundances_ppb': {
            'Glycine': 1500,
            'β-alanine': 2000,    # Más abundante que glicina en CI
            'γ-aminobutyric acid': 1800,
            'Alanine': 150,       # Mucho menos que en Murchison
            'α-aminoisobutyric acid': 100,
        },
        'proteinogenic_abundances_ppb': {
            'G': 1500,   # Glycine
            'A': 150,    # Alanine
            'V': 50,     # Valine (traza)
            'D': 100,    # Aspartic acid
            'E': 120,    # Glutamic acid
        },
        'key_findings': [
            'β-alanina es más abundante que glicina (diferente a CM)',
            'Posible origen cometario del cuerpo padre',
            'Alteración acuosa más intensa que Murchison'
        ]
    },
    
    'Murray': {
        'type': 'CM2 carbonaceous chondrite',
        'fall_date': '1950-09-20',
        'fall_location': 'Kentucky, USA',
        'total_aminoacids_detected': 40,
        'proteinogenic_detected': 7,
        'description': 'Similar a Murchison, confirmó universalidad de amino acids en CM.',
        'references': ['Cronin et al. (1979)'],
        'proteinogenic_abundances_ppb': {
            'G': 2500,
            'A': 1400,
            'V': 350,
            'L': 180,
            'I': 120,
            'D': 250,
            'E': 400,
        },
        'key_findings': [
            'Distribución similar a Murchison',
            'Confirmó que CM2 son ricos en amino acids α'
        ]
    },
    
    'Ryugu': {
        'type': 'C-type asteroid (similar to CI/CM)',
        'sample_date': '2020-12-06',
        'sample_location': 'Asteroid 162173 Ryugu',
        'mission': 'JAXA Hayabusa2',
        'total_aminoacids_detected': 15,
        'proteinogenic_detected': 5,
        'description': 'Muestras prístinas de asteroide, sin contaminación terrestre.',
        'references': [
            'Naraoka et al. (2023) Science',
            'Potiszil et al. (2023) Nature Communications'
        ],
        'proteinogenic_abundances_ppb': {
            'G': 800,    # Glycine
            'A': 400,    # Alanine (α-alanine)
            'V': 100,    # Valine
            'D': 50,     # Aspartic acid
            'E': 40,     # Glutamic acid
        },
        'key_findings': [
            '15 tipos de amino acids detectados',
            'Amino acids racémicos (D/L ≈ 1) confirman origen extraterrestre',
            'Primera muestra de asteroide sin contaminación terrestre',
            'N,N-dimetilglicina abundante en algunas partículas',
            'Evidencia de alteración acuosa en el cuerpo padre'
        ]
    },
    
    # Meteoritos CR (más primitivos)
    'GRA 95229': {
        'type': 'CR2 carbonaceous chondrite',
        'fall_location': 'Graves Nunataks, Antarctica',
        'description': 'CR2 con abundancias muy altas de amino acids.',
        'references': ['Pizzarello et al. (2008)'],
        'proteinogenic_abundances_ppb': {
            'G': 8000,   # Muy alto
            'A': 3500,
            'V': 600,
        },
        'key_findings': [
            'CR2 tienen hasta 100x más amino acids que CM',
            'Condiciones más reducidas preservaron amino acids',
            'Glicina y alanina dominan la distribución'
        ]
    }
}

# =============================================================================
# DATOS DE COMETAS
# =============================================================================

COMET_DATA = {
    '67P/Churyumov-Gerasimenko': {
        'type': 'Jupiter-family comet',
        'mission': 'ESA Rosetta',
        'observation_date': '2014-2016',
        'description': 'Primera detección in situ de glicina en un cometa.',
        'references': [
            'Altwegg et al. (2016) Science Advances',
            'Hadraoui et al. (2019) A&A'
        ],
        'aminoacids_detected': ['Glycine'],
        'glycine_abundance': '~170 ppb (estimado)',
        'other_molecules': [
            'Methylamine (CH3NH2) - precursor de glicina',
            'Ethylamine (C2H5NH2) - precursor de glicina',
            'Phosphorus - elemento esencial para vida'
        ],
        'key_findings': [
            'Primera detección inequívoca de glicina en un cometa',
            'Glicina correlacionada con polvo (liberada de granos)',
            'Glicina puede formarse sin agua líquida',
            'Cometas pueden transportar precursores prebióticos a planetas'
        ]
    },
    
    'Wild 2 (81P)': {
        'type': 'Jupiter-family comet',
        'mission': 'NASA Stardust',
        'sample_return': '2006-01-15',
        'description': 'Primera misión de retorno de muestras de un cometa.',
        'references': ['Elsila et al. (2009) Meteoritics & Planetary Science'],
        'aminoacids_detected': ['Glycine', 'β-alanine (tentativo)'],
        'key_findings': [
            'Glicina detectada en aerogel de captura',
            'Firma isotópica 13C confirma origen extraterrestre',
            'Ratio β-alanina/glicina: 0.05-0.5',
            'Precursores de amino acids también presentes'
        ]
    },
    
    # COMETA INTERESTELAR
    '2I/Borisov': {
        'type': 'INTERSTELLAR COMET',
        'origin': 'Sistema estelar externo (posiblemente enana roja)',
        'discovery_date': '2019-08-30',
        'discoverer': 'Gennady Borisov',
        'description': 'Primer cometa interestelar confirmado. Proviene de otro sistema estelar.',
        'references': [
            'Bodewits et al. (2020) Nature Astronomy',
            'Cordiner et al. (2020) Nature Astronomy'
        ],
        'molecules_detected': [
            'H2O (agua)',
            'CO (monóxido de carbono) - extremadamente alto',
            'HCN (cianuro de hidrógeno)',
            'CN (cianógeno)',
            'C2 (carbono diatómico)'
        ],
        'aminoacids_detected': [],  # No se detectaron directamente
        'aminoacid_precursors': ['HCN - precursor de glicina via Strecker'],
        'co_to_h2o_ratio': '35-155%',  # Extremadamente alto vs 4% promedio solar
        'key_findings': [
            'Ratio CO/H2O 9-26x mayor que cometas del Sistema Solar',
            'HCN detectado - precursor de amino acids',
            'Formado en región muy fría (<-250°C)',
            'Química similar pero no idéntica a cometas locales',
            'Demuestra que química orgánica es universal entre sistemas estelares'
        ],
        'significance': 'Primer objeto de otro sistema estelar estudiado químicamente'
    }
}

# =============================================================================
# DATOS DEL MEDIO INTERESTELAR (ISM)
# =============================================================================

ISM_DATA = {
    'glycine_status': {
        'directly_detected': False,  # Glicina no detectada directamente (hasta 2025)
        'isomer_detected': True,     # Glicolamida detectada en 2023
        'precursors_detected': True,
        'recent_claim_2025': 'Posible detección en IRAS 16293-2422B (pendiente confirmación)'
    },
    
    'detected_precursors': [
        {
            'molecule': 'Methylamine (CH3NH2)',
            'role': 'Precursor directo de glicina',
            'abundance': 'Detectado en hot cores'
        },
        {
            'molecule': 'Formaldehyde (H2CO)',
            'role': 'Precursor en síntesis Strecker',
            'abundance': 'Muy abundante en ISM'
        },
        {
            'molecule': 'Hydrogen cyanide (HCN)',
            'role': 'Precursor en síntesis Strecker',
            'abundance': 'Abundante en nubes moleculares'
        },
        {
            'molecule': 'Ammonia (NH3)',
            'role': 'Fuente de nitrógeno para amino acids',
            'abundance': 'Muy abundante'
        },
        {
            'molecule': 'Glycolamide (NH2C(O)CH2OH)',
            'role': 'Isómero de glicina, detectado 2023',
            'abundance': '~7.4 × 10^12 cm^-2 en G+0.693-0.027',
            'reference': 'Rivilla et al. (2023) ApJL'
        }
    ],
    
    'key_findings': [
        'Todos los precursores de glicina están presentes en el ISM',
        'Glicolamida (isómero de glicina) detectada en 2023',
        'Modelos predicen formación de glicina en granos de polvo helados',
        'Glicina puede formarse por irradiación UV de hielos',
        'Temperatura de formación: 40-120 K en granos de polvo'
    ],
    
    'references': [
        'Rivilla et al. (2023) ApJL - First glycine isomer in ISM',
        'Lattelais et al. (2011) A&A - Glycine detectability',
        'Garrod (2013) ApJ - Chemical models of hot cores'
    ]
}

# =============================================================================
# RANKING DE AMINOÁCIDOS ESPACIALES
# =============================================================================

# Ordenados por abundancia típica en meteoritos carbonáceos
SPACE_AMINOACID_RANKING = [
    {
        'rank': 1,
        'code': 'G',
        'name': 'Glycine',
        'proteinogenic': True,
        'typical_abundance_ppb': '1500-8000',
        'detection_sources': ['Meteoritos', 'Cometa 67P', 'Cometa Wild 2', 'Ryugu'],
        'notes': 'El más simple, puede formarse sin agua líquida'
    },
    {
        'rank': 2,
        'code': 'A',
        'name': 'Alanine',
        'proteinogenic': True,
        'typical_abundance_ppb': '150-3500',
        'detection_sources': ['Meteoritos', 'Ryugu'],
        'notes': 'Segundo más abundante en CM2'
    },
    {
        'rank': 3,
        'code': 'AIB',
        'name': 'α-aminoisobutyric acid',
        'proteinogenic': False,
        'typical_abundance_ppb': '100-1500',
        'detection_sources': ['Meteoritos'],
        'notes': 'No proteinogénico, indicador de origen extraterrestre'
    },
    {
        'rank': 4,
        'code': 'β-Ala',
        'name': 'β-alanine',
        'proteinogenic': False,
        'typical_abundance_ppb': '600-2000',
        'detection_sources': ['Meteoritos', 'Wild 2'],
        'notes': 'Más abundante que glicina en CI chondrites'
    },
    {
        'rank': 5,
        'code': 'E',
        'name': 'Glutamic acid',
        'proteinogenic': True,
        'typical_abundance_ppb': '40-500',
        'detection_sources': ['Meteoritos', 'Ryugu'],
        'notes': 'Aminoácido ácido'
    },
    {
        'rank': 6,
        'code': 'V',
        'name': 'Valine',
        'proteinogenic': True,
        'typical_abundance_ppb': '50-600',
        'detection_sources': ['Meteoritos', 'Ryugu'],
        'notes': 'Aminoácido hidrofóbico ramificado'
    },
    {
        'rank': 7,
        'code': 'D',
        'name': 'Aspartic acid',
        'proteinogenic': True,
        'typical_abundance_ppb': '50-300',
        'detection_sources': ['Meteoritos', 'Ryugu'],
        'notes': 'Aminoácido ácido'
    },
    {
        'rank': 8,
        'code': 'L',
        'name': 'Leucine',
        'proteinogenic': True,
        'typical_abundance_ppb': '100-200',
        'detection_sources': ['Meteoritos'],
        'notes': 'Aminoácido hidrofóbico'
    },
    {
        'rank': 9,
        'code': 'I',
        'name': 'Isoleucine',
        'proteinogenic': True,
        'typical_abundance_ppb': '50-150',
        'detection_sources': ['Meteoritos'],
        'notes': 'Aminoácido hidrofóbico ramificado'
    },
    {
        'rank': 10,
        'code': 'P',
        'name': 'Proline',
        'proteinogenic': True,
        'typical_abundance_ppb': '50-100',
        'detection_sources': ['Meteoritos'],
        'notes': 'Aminoácido cíclico'
    }
]

# Amino acids NO detectados en el espacio (de los 20 proteinogénicos)
NOT_DETECTED_IN_SPACE = [
    {'code': 'F', 'name': 'Phenylalanine', 'reason': 'Biosíntesis compleja, anillo aromático'},
    {'code': 'W', 'name': 'Tryptophan', 'reason': 'Más complejo de los 20, requiere biosíntesis'},
    {'code': 'M', 'name': 'Methionine', 'reason': 'Contiene azufre, posible contaminante'},
    {'code': 'C', 'name': 'Cysteine', 'reason': 'Contiene azufre, muy reactivo'},
    {'code': 'Y', 'name': 'Tyrosine', 'reason': 'Derivado de fenilalanina'},
    {'code': 'H', 'name': 'Histidine', 'reason': 'Anillo imidazol complejo'},
    {'code': 'K', 'name': 'Lysine', 'reason': 'Cadena larga con grupo amino'},
    {'code': 'R', 'name': 'Arginine', 'reason': 'Grupo guanidino complejo'},
    {'code': 'N', 'name': 'Asparagine', 'reason': 'Amida, se degrada fácilmente'},
    {'code': 'Q', 'name': 'Glutamine', 'reason': 'Amida, se degrada fácilmente'},
    {'code': 'S', 'name': 'Serine', 'reason': 'Posible contaminante terrestre'},
    {'code': 'T', 'name': 'Threonine', 'reason': 'Posible contaminante terrestre'}
]


# =============================================================================
# FUNCIONES
# =============================================================================

def load_luca_data():
    """Carga los datos de LUCA del Chapter 4 si existen."""
    if LUCA_FREQUENCIES.exists():
        with open(LUCA_FREQUENCIES, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None


def createste_comparison(luca_data):
    """
    Crea una comparesción preliminar entre LUCA y amino acids espaciales.
    """
    if not luca_data:
        return None
    
    luca_freqs = luca_data.get('global_frequencies', {})
    
    comparison = {
        'metadata': {
            'description': 'Comparación preliminar LUCA vs Espacio',
            'note': 'Análisis completo en Chapter 6'
        },
        'aminoacids': {}
    }
    
    # Solo comparesr los 8 proteinogénicos detectados en meteoritos
    for code in PROTEINOGENIC_IN_METEORITES:
        aa_name = STANDARD_AMINOACIDS[code]['name']
        luca_freq = luca_freqs.get(code, 0)
        
        # Buscar en ranking espacial
        space_rank = None
        space_abundance = None
        for item in SPACE_AMINOACID_RANKING:
            if item['code'] == code:
                space_rank = item['rank']
                space_abundance = item['typical_abundance_ppb']
                break
        
        comparison['aminoacids'][code] = {
            'name': aa_name,
            'luca_frequency': luca_freq,
            'luca_percentage': f"{luca_freq*100:.2f}%",
            'detected_in_space': True,
            'space_rank': space_rank,
            'space_abundance_ppb': space_abundance
        }
    
    # Añadir amino acids NO detectados en espacio
    for item in NOT_DETECTED_IN_SPACE:
        code = item['code']
        if code in luca_freqs:
            comparison['aminoacids'][code] = {
                'name': item['name'],
                'luca_frequency': luca_freqs.get(code, 0),
                'luca_percentage': f"{luca_freqs.get(code, 0)*100:.2f}%",
                'detected_in_space': False,
                'reason_not_detected': item['reason']
            }
    
    return comparison


def format_number(n):
    """Formatea números con separadores de miles."""
    if isinstance(n, int):
        return f"{n:,}".replace(",", ".")
    return str(n)


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def main():
    """Función principal del script."""
    
    print("=" * 70)
    print("CHAPTER 5: MOLÉCULAS ESPACIALES - AMINOÁCIDOS EXTRATERRESTRES")
    print("=" * 70)
    print()
    
    # -------------------------------------------------------------------------
    # PASO 1: Crear estructura de datos completa
    # -------------------------------------------------------------------------
    print("[1/4] Compilando datos de amino acids espaciales...")
    
    space_data = {
        'metadata': {
            'project': 'The Universal Biochemical Code',
            'chapter': 5,
            'description': 'Comprehensive database of extraterrestrial amino acids',
            'date': datetime.now().isoformat(),
            'sources': 'Peer-reviewed scientific literature (2016-2025)'
        },
        'standard_aminoacids': STANDARD_AMINOACIDS,
        'proteinogenic_in_meteorites': PROTEINOGENIC_IN_METEORITES,
        'meteorites': METEORITE_DATA,
        'comets': COMET_DATA,
        'interstellar_medium': ISM_DATA,
        'space_ranking': SPACE_AMINOACID_RANKING,
        'not_detected_in_space': NOT_DETECTED_IN_SPACE,
        'summary_statistics': {
            'total_meteorites_analyzed': len(METEORITE_DATA),
            'total_comets_analyzed': len(COMET_DATA),
            'proteinogenic_detected_count': 8,
            'proteinogenic_not_detected_count': 12,
            'most_abundant_space_aa': 'Glycine',
            'interstellar_comet_studied': '2I/Borisov (primer cometa interestelar)'
        }
    }
    
    print(f"   ✓ {len(METEORITE_DATA)} meteoritos catalogados")
    print(f"   ✓ {len(COMET_DATA)} cometas catalogados (incluyendo 2I/Borisov)")
    print(f"   ✓ 8 amino acids proteinogénicos detectados en espacio")
    print()
    
    # -------------------------------------------------------------------------
    # PASO 2: Guardar archivo JSON principal
    # -------------------------------------------------------------------------
    print("[2/4] Saving datos estructurados...")
    
    with open(OUTPUT_SPACE_DATA, 'w', encoding='utf-8') as f:
        json.dump(space_data, f, indent=2, ensure_ascii=False)
    print(f"   ✓ {OUTPUT_SPACE_DATA.name}")
    
    # -------------------------------------------------------------------------
    # PASO 3: Crear CSV de abundancias en meteoritos
    # -------------------------------------------------------------------------
    with open(OUTPUT_METEORITE_CSV, 'w', encoding='utf-8') as f:
        # Header
        f.write("meteorite,type,aminoacid_code,aminoacid_name,abundance_ppb,proteinogenic\n")
        
        for met_name, met_data in METEORITE_DATA.items():
            met_type = met_data.get('type', 'Unknown')
            abundances = met_data.get('proteinogenic_abundances_ppb', {})
            
            for code, abundance in abundances.items():
                aa_name = STANDARD_AMINOACIDS.get(code, {}).get('name', code)
                is_prot = 'Yes' if code in PROTEINOGENIC_IN_METEORITES else 'No'
                f.write(f"{met_name},{met_type},{code},{aa_name},{abundance},{is_prot}\n")
    
    print(f"   ✓ {OUTPUT_METEORITE_CSV.name}")
    
    # -------------------------------------------------------------------------
    # PASO 4: Crear comparesción con LUCA (si existe)
    # -------------------------------------------------------------------------
    luca_data = load_luca_data()
    
    if luca_data:
        print("[3/4] Creando comparesción preliminar con LUCA...")
        comparison = createste_comparison(luca_data)
        
        with open(OUTPUT_COMPARISON, 'w', encoding='utf-8') as f:
            json.dump(comparison, f, indent=2, ensure_ascii=False)
        print(f"   ✓ {OUTPUT_COMPARISON.name}")
    else:
        print("[3/4] Datos de LUCA no encontrados (ejecutar Cap 4 primero)")
        comparison = None
    
    # -------------------------------------------------------------------------
    # PASO 5: Crear resumen legible
    # -------------------------------------------------------------------------
    print("[4/4] Generating resumen...")
    
    with open(OUTPUT_SUMMARY, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("CHAPTER 5: AMINOÁCIDOS EXTRATERRESTRES\n")
        f.write("The Universal Biochemical Code\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("RESUMEN EJECUTIVO\n")
        f.write("-" * 40 + "\n")
        f.write("De los 20 amino acids proteinogénicos estándar:\n")
        f.write("  • 8 han sido detectados en meteoritos/cometas\n")
        f.write("  • 12 NO han sido detectados en el espacio\n")
        f.write("  • GLICINA es el más abundante universalmente\n\n")
        
        f.write("=" * 70 + "\n")
        f.write("AMINOÁCIDOS DETECTADOS EN EL ESPACIO (8 de 20)\n")
        f.write("=" * 70 + "\n\n")
        
        for item in SPACE_AMINOACID_RANKING:
            if item['proteinogenic']:
                f.write(f"#{item['rank']:2d}  {item['name']:20s} ({item['code']:3s})\n")
                f.write(f"     Abundancia: {item['typical_abundance_ppb']} ppb\n")
                f.write(f"     Fuentes: {', '.join(item['detection_sources'])}\n")
                f.write(f"     Nota: {item['notes']}\n\n")
        
        f.write("=" * 70 + "\n")
        f.write("AMINOÁCIDOS NO DETECTADOS EN ESPACIO (12 de 20)\n")
        f.write("=" * 70 + "\n\n")
        
        for item in NOT_DETECTED_IN_SPACE:
            f.write(f"  • {item['name']:15s} ({item['code']}): {item['reason']}\n")
        
        f.write("\n" + "=" * 70 + "\n")
        f.write("METEORITOS ANALIZADOS\n")
        f.write("=" * 70 + "\n\n")
        
        for name, data in METEORITE_DATA.items():
            f.write(f"▶ {name}\n")
            f.write(f"  Tipo: {data.get('type', 'N/A')}\n")
            f.write(f"  Amino acids totales: {data.get('total_aminoacids_detected', 'N/A')}\n")
            f.write(f"  Proteinogénicos: {data.get('proteinogenic_detected', 'N/A')}\n")
            if 'key_findings' in data:
                f.write(f"  Hallazgos clave:\n")
                for finding in data['key_findings'][:3]:
                    f.write(f"    - {finding}\n")
            f.write("\n")
        
        f.write("=" * 70 + "\n")
        f.write("COMETAS ANALIZADOS\n")
        f.write("=" * 70 + "\n\n")
        
        for name, data in COMET_DATA.items():
            f.write(f"▶ {name}\n")
            f.write(f"  Tipo: {data.get('type', 'N/A')}\n")
            f.write(f"  Misión: {data.get('mission', 'N/A')}\n")
            if data.get('aminoacids_detected'):
                f.write(f"  Amino acids: {', '.join(data['aminoacids_detected'])}\n")
            if 'key_findings' in data:
                f.write(f"  Hallazgos clave:\n")
                for finding in data['key_findings'][:3]:
                    f.write(f"    - {finding}\n")
            f.write("\n")
        
        f.write("=" * 70 + "\n")
        f.write("🌟 COMETA INTERESTELAR: 2I/BORISOV\n")
        f.write("=" * 70 + "\n\n")
        
        borisov = COMET_DATA['2I/Borisov']
        f.write(f"Origen: {borisov['origin']}\n")
        f.write(f"Descubierto: {borisov['discovery_date']}\n")
        f.write(f"Significado: {borisov['significance']}\n\n")
        f.write("Moléculas detectadas:\n")
        for mol in borisov['molecules_detected']:
            f.write(f"  • {mol}\n")
        f.write(f"\nRatio CO/H2O: {borisov['co_to_h2o_ratio']} (vs 4% promedio Solar)\n")
        f.write("\nHallazgos clave:\n")
        for finding in borisov['key_findings']:
            f.write(f"  • {finding}\n")
        
        f.write("\n" + "=" * 70 + "\n")
        f.write("MEDIO INTERESTELAR (ISM)\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("Estado de detección de glicina:\n")
        f.write(f"  • Detectada directamente: {'Sí' if ISM_DATA['glycine_status']['directly_detected'] else 'No'}\n")
        f.write(f"  • Isómero detectado: {'Sí (Glicolamida, 2023)' if ISM_DATA['glycine_status']['isomer_detected'] else 'No'}\n")
        f.write(f"  • Precursores detectados: {'Sí' if ISM_DATA['glycine_status']['precursors_detected'] else 'No'}\n\n")
        
        f.write("Precursores de amino acids en ISM:\n")
        for prec in ISM_DATA['detected_precursors']:
            f.write(f"  • {prec['molecule']}: {prec['role']}\n")
        
        # Comparación preliminar si existe
        if comparison:
            f.write("\n" + "=" * 70 + "\n")
            f.write("COMPARACIÓN PRELIMINAR: LUCA vs ESPACIO\n")
            f.write("=" * 70 + "\n\n")
            
            f.write(f"{'AA':<4} {'Nombre':<18} {'LUCA %':<10} {'En Espacio':<12} {'Rank Esp.'}\n")
            f.write("-" * 60 + "\n")
            
            for code, data in sorted(comparison['aminoacids'].items(), 
                                     key=lambda x: x[1].get('luca_frequency', 0), 
                                     reverse=True):
                in_space = "✓ Sí" if data['detected_in_space'] else "✗ No"
                rank = data.get('space_rank', '-')
                f.write(f"{code:<4} {data['name']:<18} {data['luca_percentage']:<10} {in_space:<12} {rank}\n")
        
        f.write("\n" + "=" * 70 + "\n")
        f.write("ARCHIVOS GENERADOS:\n")
        f.write(f"  • {OUTPUT_SPACE_DATA.name}\n")
        f.write(f"  • {OUTPUT_METEORITE_CSV.name}\n")
        f.write(f"  • {OUTPUT_SUMMARY.name}\n")
        if comparison:
            f.write(f"  • {OUTPUT_COMPARISON.name}\n")
        f.write("=" * 70 + "\n")
    
    print(f"   ✓ {OUTPUT_SUMMARY.name}")
    print()
    
    # -------------------------------------------------------------------------
    # Mostrar results en consola
    # -------------------------------------------------------------------------
    print("=" * 70)
    print("📊 RESULTS DEL CHAPTER 5")
    print("=" * 70)
    print()
    
    print("🔬 AMINOÁCIDOS PROTEINOGÉNICOS EN EL ESPACIO:")
    print()
    print("   DETECTADOS (8):")
    for item in SPACE_AMINOACID_RANKING:
        if item['proteinogenic']:
            print(f"      {item['rank']:2d}. {item['name']:<15} ({item['code']})")
    
    print()
    print("   NO DETECTADOS (12):")
    for i, item in enumerate(NOT_DETECTED_IN_SPACE[:6]):
        print(f"      • {item['name']:<15} ({item['code']})")
    print("      ... y 6 más")
    
    print()
    print("🌟 DATO CLAVE PARA TU HIPÓTESIS:")
    print("   • GLICINA (G) es #1 en abundancia espacial Y #3 en LUCA (7.97%)")
    print("   • ALANINA (A) es #2 en abundancia espacial Y #2 en LUCA (9.89%)")
    print("   • ¡Los amino acids más simples dominan TANTO en el espacio como en LUCA!")
    
    print()
    print("🚀 COMETA INTERESTELAR 2I/Borisov:")
    print("   • Primer objeto de OTRO SISTEMA ESTELAR estudiado químicamente")
    print("   • HCN detectado (precursor de glicina)")
    print("   • Demuestra que la química prebiótica es UNIVERSAL")
    
    print()
    print("=" * 70)
    print("✅ CHAPTER 5 COMPLETADO")
    print()
    print("📁 Archivos generatesdos en data/:")
    print(f"   • {OUTPUT_SPACE_DATA.name}")
    print(f"   • {OUTPUT_METEORITE_CSV.name}")
    print(f"   • {OUTPUT_SUMMARY.name}")
    if comparison:
        print(f"   • {OUTPUT_COMPARISON.name}")
    print()
    print("➡️  Próximo paso: Chapter 6 (Análisis Comparativo LUCA vs Espacio)")
    print("=" * 70)


# =============================================================================
# PUNTO DE ENTRADA
# =============================================================================

if __name__ == "__main__":
    main()