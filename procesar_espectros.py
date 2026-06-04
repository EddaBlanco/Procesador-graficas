#!/usr/bin/env python3
"""
Automatizador de espectros 
Procesa todos los CSV de una carpeta y genera gráficos estáticos e interactivos
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from datetime import datetime
import re

# Configuración
FRECUENCIA_HI_MHZ = 1420.405751  # Línea de hidrógeno en reposo (MHz)

def extraer_info_nombre(nombre_archivo):
    """
    Extrae información del nombre del archivo
    Formato esperado: YYYY-MM-DD_HH.MM.SS.ms_Localidad_Azimut_Elevacion_spectrum.csv
    """
    info = {
        'fecha': None,
        'hora': None,
        'localidad': None,
        'azimut': None,
        'elevacion': None,
        'nombre_original': nombre_archivo
    }
    
    try:
        # Eliminar extensión
        nombre_sin_ext = nombre_archivo.replace('.csv', '')
        
        # Patrón para extraer información
        fecha_match = re.search(r'(\d{4}-\d{2}-\d{2})', nombre_sin_ext)
        if fecha_match:
            info['fecha'] = fecha_match.group(1)
        
        # Buscar hora (HH.MM.SS.ms)
        hora_match = re.search(r'(\d{2}\.\d{2}\.\d{2}\.\d+)', nombre_sin_ext)
        if hora_match:
            info['hora'] = hora_match.group(1)
        
        # Buscar números al final (azimut y elevacion)
        numeros = re.findall(r'(\d+)', nombre_sin_ext)
        if len(numeros) >= 2:
            info['azimut'] = int(numeros[-2])
            info['elevacion'] = int(numeros[-1])
        
        # Extraer localidad (todo lo que está entre la hora y los números importante)
        if info['hora']:
            resto = nombre_sin_ext.split(info['hora'])[-1] if info['hora'] in nombre_sin_ext else nombre_sin_ext
            # Eliminar los números finales y "_spectrum"
            resto = re.sub(r'_\d+_\d+_spectrum$', '', resto)
            resto = resto.strip('_')
            if resto:
                info['localidad'] = resto.replace('_', ' ')
    except Exception as e:
        print(f"  ⚠️ Error extrayendo info del nombre: {e}")
    
    return info

def cargar_espectro(archivo_csv):
    """
    Carga un archivo CSV de espectro 
    """
    try:
        # Intentar cargar con numpy
        datos = np.loadtxt(archivo_csv, delimiter=',')
        
        if datos.ndim == 1 or datos.shape[1] < 2:
            # Puede ser que tenga encabezado o formato diferente
            datos = np.genfromtxt(archivo_csv, delimiter=',', skip_header=1)
        
        if datos.ndim == 1:
            print(f"Formato inesperado, intentando parseo manual...")
            frecuencias = []
            intensidades = []
            with open(archivo_csv, 'r') as f:
                for linea in f:
                    linea = linea.strip()
                    if linea and ',' in linea:
                        partes = linea.split(',')
                        if len(partes) >= 2:
                            try:
                                frecuencias.append(float(partes[0]))
                                intensidades.append(float(partes[1]))
                            except:
                                pass
            if frecuencias:
                frecuencias = np.array(frecuencias)
                intensidades = np.array(intensidades)
            else:
                return None, None
        else:
            frecuencias = datos[:, 0]
            intensidades = datos[:, 1]
        
        # Convertir frecuencias a MHz
        if frecuencias[0] > 1e6:  # Está en Hz
            frecuencias_mhz = frecuencias / 1e6
        else:
            frecuencias_mhz = frecuencias
        
        return frecuencias_mhz, intensidades
    
    except Exception as e:
        print(f"  ❌ Error cargando {archivo_csv}: {e}")
        return None, None

def analizar_espectro(frecuencias, intensidades, info):
    """
    Analiza el espectro para encontrar características
    """
    resultados = {
        'pico_maximo': np.max(intensidades),
        'indice_pico': np.argmax(intensidades),
        'frecuencia_pico_mhz': frecuencias[np.argmax(intensidades)] if len(frecuencias) > 0 else None,
        'snr': None,
        'ruido_fondo': None,
        'velocidad_radial_kms': None
    }
    
    # Calcular ruido de fondo (últimas muestras donde no hay señal)
    if len(intensidades) > 100:
        fondo = intensidades[-100:]
        resultados['ruido_fondo'] = np.mean(fondo)
        resultados['snr'] = (resultados['pico_maximo'] - resultados['ruido_fondo']) / resultados['ruido_fondo'] if resultados['ruido_fondo'] > 0 else 0
    
    # Calcular velocidad radial si encontramos el pico
    if resultados['frecuencia_pico_mhz'] and resultados['pico_maximo'] > (resultados.get('ruido_fondo', 0) * 2):
        f_obs_mhz = resultados['frecuencia_pico_mhz']
        c_kms = 299792.458  # velocidad de la luz en km/s
        velocidad = c_kms * (FRECUENCIA_HI_MHZ - f_obs_mhz) / FRECUENCIA_HI_MHZ
        resultados['velocidad_radial_kms'] = velocidad
    
    return resultados

def generar_grafico_estatico(frecuencias, intensidades, info, resultados, archivo_salida):
    """
    Genera un gráfico estático PNG
    """
    plt.figure(figsize=(14, 8))
    
    # Graficar espectro
    plt.plot(frecuencias, intensidades, 'b-', linewidth=1.5, label='Espectro')
    
    # Marcar línea de hidrógeno en reposo
    plt.axvline(x=FRECUENCIA_HI_MHZ, color='r', linestyle='--', alpha=0.7, 
                label=f'Línea HI (reposo: {FRECUENCIA_HI_MHZ:.3f} MHz)')
    
    # Marcar pico máximo
    if resultados['frecuencia_pico_mhz']:
        plt.axvline(x=resultados['frecuencia_pico_mhz'], color='g', linestyle=':', alpha=0.7,
                    label=f'Pico máximo: {resultados["frecuencia_pico_mhz"]:.3f} MHz')
        plt.scatter([resultados['frecuencia_pico_mhz']], [resultados['pico_maximo']], 
                   color='g', s=50, zorder=5)
    
    # Configurar gráfico
    plt.xlabel('Frecuencia (MHz)', fontsize=12)
    plt.ylabel('Intensidad', fontsize=12)
    
    # Título con información
    titulo = f'Espectro - {info.get("localidad", "Desconocido")}\n'
    if info.get('fecha'):
        titulo += f'Fecha: {info["fecha"]} - Hora: {info.get("hora", "?")} | '
    if info.get('azimut') and info.get('elevacion'):
        titulo += f'Azimut: {info["azimut"]}° - Elevación: {info["elevacion"]}°'
    plt.title(titulo, fontsize=12)
    
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right')
    
    # Ajustar límites para enfocar en la zona de interés
    plt.xlim(min(frecuencias), max(frecuencias))
    
    # Añadir texto con resultados
    texto_resultados = f"Pico máximo: {resultados['pico_maximo']:.1f}\n"
    if resultados.get('snr'):
        texto_resultados += f"SNR: {resultados['snr']:.2f}\n"
    if resultados.get('velocidad_radial_kms'):
        texto_resultados += f"Velocidad radial: {resultados['velocidad_radial_kms']:+.1f} km/s"
    plt.text(0.02, 0.98, texto_resultados, transform=plt.gca().transAxes,
             fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(archivo_salida, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Gráfico estático guardado: {archivo_salida}")

def generar_grafico_interactivo(frecuencias, intensidades, info, resultados, archivo_salida):
    """
    Genera un gráfico interactivo HTML con Plotly
    """
    # Crear figura
    fig = go.Figure()
    
    # Añadir espectro
    fig.add_trace(go.Scatter(
        x=frecuencias,
        y=intensidades,
        mode='lines',
        name='Espectro',
        line=dict(color='blue', width=1.5),
        hovertemplate='Frecuencia: %{x:.3f} MHz<br>Intensidad: %{y:.1f}<extra></extra>'
    ))
    
    # Añadir línea de hidrógeno en reposo
    fig.add_vline(x=FRECUENCIA_HI_MHZ, line_dash="dash", line_color="red",
                  annotation_text=f"HI (reposo)<br>{FRECUENCIA_HI_MHZ:.3f} MHz",
                  annotation_position="top")
    
    # Añadir pico máximo si existe
    if resultados.get('frecuencia_pico_mhz'):
        fig.add_vline(x=resultados['frecuencia_pico_mhz'], line_dash="dot", line_color="green",
                      annotation_text=f"Pico máximo<br>{resultados['frecuencia_pico_mhz']:.3f} MHz",
                      annotation_position="top")
        fig.add_trace(go.Scatter(
            x=[resultados['frecuencia_pico_mhz']],
            y=[resultados['pico_maximo']],
            mode='markers',
            name='Pico máximo',
            marker=dict(color='green', size=10, symbol='circle')
        ))
    
    # Configurar layout
    titulo = f'Espectro - {info.get("localidad", "Desconocido")}'
    if info.get('fecha'):
        titulo += f'<br><sub>{info["fecha"]} - Hora: {info.get("hora", "?")} | '
    if info.get('azimut') and info.get('elevacion'):
        titulo += f'Azimut: {info["azimut"]}° - Elevación: {info["elevacion"]}°</sub>'
    
    fig.update_layout(
        title=titulo,
        xaxis_title='Frecuencia (MHz)',
        yaxis_title='Intensidad',
        template='plotly_white',
        hovermode='x unified',
        width=1200,
        height=700,
        xaxis=dict(range=[min(frecuencias), max(frecuencias)]),
        yaxis=dict(title='Intensidad')
    )
    
    # Añadir anotaciones con resultados
    anotaciones = []
    y_pos = 0.95
    if resultados.get('snr'):
        anotaciones.append(dict(
            x=0.02, y=y_pos, xref='paper', yref='paper',
            text=f"SNR: {resultados['snr']:.2f}",
            showarrow=False, font=dict(size=12)
        ))
        y_pos -= 0.05
    if resultados.get('velocidad_radial_kms'):
        anotaciones.append(dict(
            x=0.02, y=y_pos, xref='paper', yref='paper',
            text=f"Velocidad radial: {resultados['velocidad_radial_kms']:+.1f} km/s",
            showarrow=False, font=dict(size=12)
        ))
    
    fig.update_layout(annotations=anotaciones)
    
    # Guardar como HTML
    fig.write_html(archivo_salida)
    print(f" Gráfico interactivo guardado: {archivo_salida}")

def generar_reporte_tabla(todos_resultados, archivo_salida):
    """
    Genera un reporte en CSV con todos los resultados
    """
    df = pd.DataFrame(todos_resultados)
    df.to_csv(archivo_salida, index=False, encoding='utf-8')
    print(f" Reporte guardado: {archivo_salida}")

def procesar_carpeta(carpeta_entrada, carpeta_salida='graf'):
    """
    Procesa todos los CSV en una carpeta
    """
    # Crear carpeta de salida si no existe
    os.makedirs(carpeta_salida, exist_ok=True)
    
    # Buscar todos los archivos CSV
    archivos_csv = [f for f in os.listdir(carpeta_entrada) if f.endswith('.csv')]
    
    if not archivos_csv:
        print(f"❌ No se encontraron archivos CSV en {carpeta_entrada}")
        return
    
    print(f"Encontrados {len(archivos_csv)} archivos CSV")
    print("=" * 60)
    
    todos_resultados = []
    
    for i, archivo in enumerate(archivos_csv, 1):
        print(f"\n[{i}/{len(archivos_csv)}] Procesando: {archivo}")
        
        # Extraer información del nombre
        info = extraer_info_nombre(archivo)
        
        # Cargar datos
        ruta_completa = os.path.join(carpeta_entrada, archivo)
        frecuencias, intensidades = cargar_espectro(ruta_completa)
        
        if frecuencias is None or len(frecuencias) == 0:
            print(f"  ❌ No se pudieron cargar los datos")
            continue
        
        # Analizar espectro
        resultados = analizar_espectro(frecuencias, intensidades, info)
        
        # Guardar resultados para el reporte
        registro = {
            'archivo': archivo,
            'fecha': info.get('fecha', ''),
            'hora': info.get('hora', ''),
            'localidad': info.get('localidad', ''),
            'azimut': info.get('azimut', ''),
            'elevacion': info.get('elevacion', ''),
            'pico_maximo': resultados['pico_maximo'],
            'frecuencia_pico_mhz': resultados['frecuencia_pico_mhz'],
            'ruido_fondo': resultados.get('ruido_fondo', ''),
            'snr': resultados.get('snr', ''),
            'velocidad_radial_kms': resultados.get('velocidad_radial_kms', '')
        }
        todos_resultados.append(registro)
        
        # Generar nombre base para los archivos de salida
        nombre_base = os.path.splitext(archivo)[0]
        
        # Generar gráfico estático (PNG)
        archivo_png = os.path.join(carpeta_salida, f"{nombre_base}.png")
        generar_grafico_estatico(frecuencias, intensidades, info, resultados, archivo_png)
        
        # Generar gráfico interactivo (HTML)
        archivo_html = os.path.join(carpeta_salida, f"{nombre_base}.html")
        generar_grafico_interactivo(frecuencias, intensidades, info, resultados, archivo_html)
        
        print(f"  ✅ Procesado correctamente")
    
    # Generar reporte general
    if todos_resultados:
        archivo_reporte = os.path.join(carpeta_salida, "reporte_espectros.csv")
        generar_reporte_tabla(todos_resultados, archivo_reporte)
    
    print("\n" + "=" * 60)
    print(f"✅ Procesamiento completado!")
    print(f" Resultados guardados en: {carpeta_salida}/")
    print(f"{len(todos_resultados)} espectros procesados")

def main():
    import sys
    
    # Configurar carpeta de entrada
    if len(sys.argv) > 1:
        carpeta_entrada = sys.argv[1]
    else:
        # Usar la carpeta actual por defecto
        carpeta_entrada = os.getcwd()
    
    if len(sys.argv) > 2:
        carpeta_salida = sys.argv[2]
    else:
        carpeta_salida = 'graf'
    
    print("Procesador Automático de Espectros")
    print("=" * 60)
    print(f" Carpeta de entrada: {carpeta_entrada}")
    print(f" Carpeta de salida: {carpeta_salida}")
    print("=" * 60)
    
    procesar_carpeta(carpeta_entrada, carpeta_salida)

if __name__ == "__main__":
    main()

    #entrada: C:\Users\30edd\Desktop\Uni\TFG\observaciones\Ver-graficas\observaciones
    #salida: C:\Users\30edd\Desktop\Uni\TFG\observaciones\Ver-graficas\graf