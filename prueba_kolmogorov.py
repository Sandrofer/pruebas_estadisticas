import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

try:
    # ========================================
    # 1. PREPARACIÓN DE DATOS
    # ========================================
    print("=" * 70)
    print("PRUEBA DE KOLMOGOROV-SMIRNOV PARA NORMALIDAD")
    print("=" * 70)

    # Datos organizados por semestre
    datos_por_semestre = {
        1: [1, 1, 1, 1, 2],
        2: [1, 2, 3, 1, 2],
        3: [1, 1, 1, 2, 1],
        4: [3, 5, 2, 3, 5],
        5: [2, 2, 3, 3, 4],
        6: [4, 2, 1, 4, 2],
        7: [3, 4, 4, 4, 5],
        8: [7, 8, 6, 6, 7]
    }

    # Crear dataset completo
    semestres = []
    lenguajes = []

    for semestre, valores in datos_por_semestre.items():
        for valor in valores:
            semestres.append(semestre)
            lenguajes.append(valor)

    # Crear DataFrame
    df = pd.DataFrame({
        'Semestre': semestres,
        'Lenguajes': lenguajes
    })

    print("\n--- DATOS RECOPILADOS ---")
    print(f"Total de estudiantes encuestados: {len(df)}")
    
    print("\n--- DATOS POR SEMESTRE ---")
    for sem, leng in datos_por_semestre.items():
        print(f"Semestre {sem}: {leng}")

    print("\n--- ESTADÍSTICAS DESCRIPTIVAS ---")
    print(f"Media: {df['Lenguajes'].mean():.3f}")
    print(f"Mediana: {df['Lenguajes'].median():.3f}")
    print(f"Desviación estándar: {df['Lenguajes'].std(ddof=1):.3f}")
    print(f"Mínimo: {df['Lenguajes'].min()}")
    print(f"Máximo: {df['Lenguajes'].max()}")

    # ========================================
    # 2. PRUEBA DE KOLMOGOROV-SMIRNOV
    # ========================================
    print("\n" + "=" * 70)
    print("APLICANDO PRUEBA DE KOLMOGOROV-SMIRNOV")
    print("=" * 70)

    # Calcular parámetros de la distribución normal teórica
    media = df['Lenguajes'].mean()
    desv_est = df['Lenguajes'].std(ddof=1)
    
    # Realizar la prueba K-S
    estadistico_ks, p_valor = stats.kstest(df['Lenguajes'], 'norm', args=(media, desv_est))

    print(f"\nHipótesis:")
    print(f"  H0 (Hipótesis nula): Los datos siguen una distribución normal")
    print(f"  H1 (Hipótesis alternativa): Los datos NO siguen una distribución normal")
    
    print(f"\nParámetros de la distribución normal teórica:")
    print(f"  Media (μ): {media:.3f}")
    print(f"  Desviación estándar (σ): {desv_est:.3f}")
    
    print(f"\nResultados de la prueba:")
    print(f"  Estadístico K-S: {estadistico_ks:.4f}")
    print(f"  Valor p: {p_valor:.4f}")
    print(f"  Nivel de significancia (α): 0.05")

    # ========================================
    # 3. CONCLUSIÓN
    # ========================================
    print("\n" + "=" * 70)
    print("CONCLUSIÓN")
    print("=" * 70)

    alpha = 0.05
    
    if p_valor > alpha:
        print(f"\n✓ NO SE RECHAZA H0")
        print(f"\nComo p-valor ({p_valor:.4f}) > α ({alpha}), NO hay evidencia suficiente")
        print(f"para rechazar la hipótesis nula.")
        print(f"\n→ CONCLUSIÓN: Los datos de 'Lenguajes de Programación' SÍ siguen")
        print(f"  una distribución normal con un nivel de confianza del 95%.")
    else:
        print(f"\n✗ SE RECHAZA H0")
        print(f"\nComo p-valor ({p_valor:.4f}) ≤ α ({alpha}), hay evidencia suficiente")
        print(f"para rechazar la hipótesis nula.")
        print(f"\n→ CONCLUSIÓN: Los datos de 'Lenguajes de Programación' NO siguen")
        print(f"  una distribución normal con un nivel de confianza del 95%.")

    # ========================================
    # 4. VISUALIZACIONES
    # ========================================
    print("\n" + "=" * 70)
    print("GENERANDO GRÁFICOS EXPLICATIVOS...")
    print("=" * 70)

    fig = plt.figure(figsize=(15, 10))

    # GRÁFICO 1: Histograma con curva normal teórica
    ax1 = plt.subplot(2, 3, 1)
    n, bins, patches = plt.hist(df['Lenguajes'], bins=8, density=True, 
                                 edgecolor='black', color='skyblue', alpha=0.7)
    
    # Agregar curva normal teórica
    x = np.linspace(df['Lenguajes'].min()-1, df['Lenguajes'].max()+1, 100)
    plt.plot(x, stats.norm.pdf(x, media, desv_est), 'r-', linewidth=2, 
             label=f'Normal(μ={media:.2f}, σ={desv_est:.2f})')
    
    plt.xlabel('Número de Lenguajes', fontsize=10)
    plt.ylabel('Densidad de Probabilidad', fontsize=10)
    plt.title('GRÁFICO 1: Histograma vs Distribución Normal Teórica', 
              fontsize=11, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # GRÁFICO 2: Q-Q Plot
    ax2 = plt.subplot(2, 3, 2)
    stats.probplot(df['Lenguajes'], dist="norm", plot=plt)
    plt.title('GRÁFICO 2: Q-Q Plot\n(Prueba visual de normalidad)', 
              fontsize=11, fontweight='bold')
    plt.grid(True, alpha=0.3)

    # GRÁFICO 3: Función de Distribución Acumulada (CDF)
    ax3 = plt.subplot(2, 3, 3)
    datos_ordenados = np.sort(df['Lenguajes'])
    cdf_empirica = np.arange(1, len(datos_ordenados) + 1) / len(datos_ordenados)
    cdf_teorica = stats.norm.cdf(datos_ordenados, media, desv_est)
    
    plt.plot(datos_ordenados, cdf_empirica, 'bo-', linewidth=2, 
             markersize=6, label='CDF Empírica (datos)', alpha=0.7)
    plt.plot(datos_ordenados, cdf_teorica, 'r-', linewidth=2, 
             label='CDF Teórica (normal)')
    
    # Mostrar la máxima diferencia (estadístico K-S)
    max_diff_idx = np.argmax(np.abs(cdf_empirica - cdf_teorica))
    plt.vlines(datos_ordenados[max_diff_idx], 
               cdf_teorica[max_diff_idx], cdf_empirica[max_diff_idx],
               colors='green', linestyles='dashed', linewidth=2,
               label=f'Máx. diferencia = {estadistico_ks:.4f}')
    
    plt.xlabel('Número de Lenguajes', fontsize=10)
    plt.ylabel('Probabilidad Acumulada', fontsize=10)
    plt.title('GRÁFICO 3: CDF Empírica vs Teórica\n(Base de la prueba K-S)', 
              fontsize=11, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # GRÁFICO 4: Box Plot
    ax4 = plt.subplot(2, 3, 4)
    plt.boxplot(df['Lenguajes'], vert=True, patch_artist=True,
                boxprops=dict(facecolor='lightblue', alpha=0.7),
                medianprops=dict(color='red', linewidth=2))
    plt.ylabel('Número de Lenguajes', fontsize=10)
    plt.title('GRÁFICO 4: Box Plot\n(Visualización de distribución y outliers)', 
              fontsize=11, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')

    # GRÁFICO 5: Distribución por semestre
    ax5 = plt.subplot(2, 3, 5)
    for semestre in range(1, 9):
        datos_sem = [datos_por_semestre[semestre]]
        plt.boxplot(datos_sem, positions=[semestre], widths=0.6,
                   patch_artist=True, 
                   boxprops=dict(facecolor='lightgreen', alpha=0.6))
    
    plt.xlabel('Semestre', fontsize=10)
    plt.ylabel('Número de Lenguajes', fontsize=10)
    plt.title('GRÁFICO 5: Distribución por Semestre', 
              fontsize=11, fontweight='bold')
    plt.xticks(range(1, 9))
    plt.grid(True, alpha=0.3, axis='y')

    # GRÁFICO 6: Resumen de resultados
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    resultado = "NO SE RECHAZA H0\n(Datos normales)" if p_valor > alpha else "SE RECHAZA H0\n(Datos NO normales)"
    color_resultado = 'green' if p_valor > alpha else 'red'
    
    resumen_texto = f"""
    RESULTADOS DE LA PRUEBA K-S
    {'='*45}
    
    Muestra:
      • Total de datos: {len(df)}
      • Rango: [{df['Lenguajes'].min()} - {df['Lenguajes'].max()}]
      • Media: {media:.3f}
      • Desv. Estándar: {desv_est:.3f}
    
    Prueba Kolmogorov-Smirnov:
      • Estadístico K-S: {estadistico_ks:.4f}
      • Valor p: {p_valor:.4f}
      • Nivel α: 0.05
    
    Decisión:
      • {resultado}
    
    Interpretación:
      El estadístico K-S mide la máxima
      distancia entre la CDF empírica y
      la CDF teórica normal.
      
      {'Un p-valor > 0.05 indica que los' if p_valor > alpha else 'Un p-valor ≤ 0.05 indica que los'}
      {'datos son consistentes con una' if p_valor > alpha else 'datos NO son consistentes con'}
      {'distribución normal.' if p_valor > alpha else 'una distribución normal.'}
    """
    
    ax6.text(0.05, 0.5, resumen_texto, fontsize=9, family='monospace',
             verticalalignment='center', 
             bbox=dict(boxstyle='round', facecolor=color_resultado, alpha=0.2))

    plt.suptitle('ANÁLISIS DE NORMALIDAD - PRUEBA DE KOLMOGOROV-SMIRNOV', 
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Guardar gráfico
    plt.savefig('prueba_kolmogorov_smirnov.png', dpi=300, bbox_inches='tight')
    print("\n✓ Gráficos guardados como 'prueba_kolmogorov_smirnov.png'")
    plt.show()

    print("\n" + "=" * 70)
    print("ANÁLISIS COMPLETADO")
    print("=" * 70)

except Exception as e:
    print(f"\n❌ ERROR: {str(e)}")
    print(f"Tipo de error: {type(e).__name__}")
    import traceback
    print("\nDetalles del error:")
    traceback.print_exc()