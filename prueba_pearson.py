import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

try:
    # ========================================
    # 1. PREPARACIÓN DE DATOS
    # ========================================
    print("=" * 70)
    print("CORRELACIÓN DE PEARSON: SEMESTRES VS LENGUAJES DE PROGRAMACIÓN")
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
        print(f"Semestre {sem}: {leng} → Promedio: {np.mean(leng):.2f}")

    print("\n--- ESTADÍSTICAS DESCRIPTIVAS ---")
    print("\nVariable: SEMESTRE")
    print(f"  Media: {df['Semestre'].mean():.3f}")
    print(f"  Desviación estándar: {df['Semestre'].std(ddof=1):.3f}")
    
    print("\nVariable: LENGUAJES")
    print(f"  Media: {df['Lenguajes'].mean():.3f}")
    print(f"  Desviación estándar: {df['Lenguajes'].std(ddof=1):.3f}")
    print(f"  Mínimo: {df['Lenguajes'].min()}")
    print(f"  Máximo: {df['Lenguajes'].max()}")

    # ========================================
    # 2. CORRELACIÓN DE PEARSON
    # ========================================
    print("\n" + "=" * 70)
    print("APLICANDO CORRELACIÓN DE PEARSON")
    print("=" * 70)

    # Calcular correlación de Pearson
    coef_pearson, p_valor = stats.pearsonr(df['Semestre'], df['Lenguajes'])

    print(f"\nHipótesis:")
    print(f"  H₀: No existe correlación lineal significativa entre el semestre")
    print(f"      cursado y el número de lenguajes de programación conocidos.")
    print(f"  H₁: Existe correlación lineal significativa entre el semestre")
    print(f"      cursado y el número de lenguajes de programación conocidos.")
    
    print(f"\nResultados de la prueba:")
    print(f"  Coeficiente de correlación de Pearson (r): {coef_pearson:.4f}")
    if p_valor < 0.0001:
        print(f"  Valor p: {p_valor:.4e} (p < 0.0001)")
    else:
        print(f"  Valor p: {p_valor:.6f}")
    print(f"  Nivel de significancia (α): 0.05")

    # Coeficiente de determinación
    r_cuadrado = coef_pearson ** 2
    print(f"  Coeficiente de determinación (R²): {r_cuadrado:.4f}")

    # ========================================
    # 3. INTERPRETACIÓN
    # ========================================
    print("\n" + "=" * 70)
    print("INTERPRETACIÓN DE RESULTADOS")
    print("=" * 70)

    # Interpretar la fuerza de la correlación
    abs_corr = abs(coef_pearson)
    if abs_corr < 0.3:
        fuerza = "DÉBIL"
    elif abs_corr < 0.7:
        fuerza = "MODERADA"
    else:
        fuerza = "FUERTE"

    # Interpretar la dirección
    if coef_pearson > 0:
        direccion = "POSITIVA"
        significado = "A mayor número de semestres, mayor cantidad de lenguajes"
    elif coef_pearson < 0:
        direccion = "NEGATIVA"
        significado = "A mayor número de semestres, menor cantidad de lenguajes"
    else:
        direccion = "NULA"
        significado = "No hay relación lineal"

    print(f"\n1. FUERZA DE LA CORRELACIÓN:")
    print(f"   → {fuerza} (|r| = {abs_corr:.4f})")
    print(f"   Escala: Débil (0-0.3), Moderada (0.3-0.7), Fuerte (0.7-1.0)")

    print(f"\n2. DIRECCIÓN DE LA CORRELACIÓN:")
    print(f"   → {direccion} (r = {coef_pearson:.4f})")
    print(f"   {significado}")

    print(f"\n3. COEFICIENTE DE DETERMINACIÓN (R²):")
    print(f"   → {r_cuadrado:.4f} ({r_cuadrado*100:.2f}%)")
    print(f"   Esto significa que el {r_cuadrado*100:.2f}% de la variabilidad en")
    print(f"   'Lenguajes' puede explicarse por 'Semestre'")

    # ========================================
    # 4. CONCLUSIÓN
    # ========================================
    print("\n" + "=" * 70)
    print("CONCLUSIÓN")
    print("=" * 70)

    alpha = 0.05
    
    if p_valor < alpha:
        print(f"\n✓ SE RECHAZA H₀")
        if p_valor < 0.0001:
            print(f"\nComo p-valor ({p_valor:.4e}) < α ({alpha}), hay evidencia estadísticamente")
        else:
            print(f"\nComo p-valor ({p_valor:.6f}) < α ({alpha}), hay evidencia estadísticamente")
        print(f"significativa para rechazar la hipótesis nula.")
        print(f"\n→ CONCLUSIÓN: SÍ existe una correlación lineal {fuerza} {direccion}")
        print(f"  entre el semestre cursado y el número de lenguajes de programación")
        print(f"  conocidos, con un nivel de confianza del 95%.")
    else:
        print(f"\n✗ NO SE RECHAZA H₀")
        print(f"\nComo p-valor ({p_valor:.6f}) ≥ α ({alpha}), NO hay evidencia suficiente")
        print(f"para rechazar la hipótesis nula.")
        print(f"\n→ CONCLUSIÓN: NO existe correlación lineal significativa entre")
        print(f"  el semestre cursado y el número de lenguajes de programación")
        print(f"  conocidos, con un nivel de confianza del 95%.")

    # ========================================
    # 5. VISUALIZACIONES
    # ========================================
    print("\n" + "=" * 70)
    print("GENERANDO GRÁFICOS EXPLICATIVOS...")
    print("=" * 70)

    fig = plt.figure(figsize=(16, 10))

    # GRÁFICO 1: Diagrama de dispersión con línea de regresión
    ax1 = plt.subplot(2, 3, 1)
    plt.scatter(df['Semestre'], df['Lenguajes'], alpha=0.6, s=100, 
                color='blue', edgecolors='black', linewidth=1.5)
    
    # Calcular y graficar línea de regresión
    z = np.polyfit(df['Semestre'], df['Lenguajes'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df['Semestre'].min(), df['Semestre'].max(), 100)
    plt.plot(x_line, p(x_line), "r--", linewidth=2.5, 
             label=f'Regresión: y = {z[0]:.3f}x + {z[1]:.3f}')
    
    # Formatear p-valor para el título
    if p_valor < 0.0001:
        p_texto = f"p < 0.0001"
    else:
        p_texto = f"p = {p_valor:.6f}"
    
    plt.xlabel('Semestre', fontsize=11, fontweight='bold')
    plt.ylabel('Número de Lenguajes', fontsize=11, fontweight='bold')
    plt.title(f'GRÁFICO 1: Diagrama de Dispersión\nr = {coef_pearson:.4f}, {p_texto}', 
              fontsize=12, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xticks(range(1, 9))

    # GRÁFICO 2: Promedios por semestre con línea de tendencia
    ax2 = plt.subplot(2, 3, 2)
    promedios = df.groupby('Semestre')['Lenguajes'].mean()
    semestres_unicos = promedios.index
    
    plt.plot(semestres_unicos, promedios.values, 'o-', color='green', 
             linewidth=2.5, markersize=10, markeredgecolor='black', 
             markeredgewidth=1.5, label='Promedio por semestre')
    
    # Línea de tendencia de promedios
    z_prom = np.polyfit(semestres_unicos, promedios.values, 1)
    p_prom = np.poly1d(z_prom)
    plt.plot(semestres_unicos, p_prom(semestres_unicos), "--", 
             color='red', linewidth=2, alpha=0.7, label='Tendencia')
    
    plt.xlabel('Semestre', fontsize=11, fontweight='bold')
    plt.ylabel('Promedio de Lenguajes', fontsize=11, fontweight='bold')
    plt.title('GRÁFICO 2: Promedios por Semestre', 
              fontsize=12, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xticks(range(1, 9))

    # GRÁFICO 3: Box plots por semestre
    ax3 = plt.subplot(2, 3, 3)
    data_boxplot = [datos_por_semestre[i] for i in range(1, 9)]
    bp = plt.boxplot(data_boxplot, labels=range(1, 9), patch_artist=True,
                     boxprops=dict(facecolor='lightblue', alpha=0.7),
                     medianprops=dict(color='red', linewidth=2),
                     whiskerprops=dict(linewidth=1.5),
                     capprops=dict(linewidth=1.5))
    
    plt.xlabel('Semestre', fontsize=11, fontweight='bold')
    plt.ylabel('Número de Lenguajes', fontsize=11, fontweight='bold')
    plt.title('GRÁFICO 3: Distribución por Semestre', 
              fontsize=12, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')

    # GRÁFICO 4: Matriz de correlación visual
    ax4 = plt.subplot(2, 3, 4)
    correlacion_matriz = df[['Semestre', 'Lenguajes']].corr()
    im = ax4.imshow(correlacion_matriz, cmap='coolwarm', aspect='auto', 
                    vmin=-1, vmax=1)
    
    # Añadir valores en las celdas
    for i in range(2):
        for j in range(2):
            text = ax4.text(j, i, f'{correlacion_matriz.iloc[i, j]:.3f}',
                           ha="center", va="center", color="black", 
                           fontsize=14, fontweight='bold')
    
    ax4.set_xticks([0, 1])
    ax4.set_yticks([0, 1])
    ax4.set_xticklabels(['Semestre', 'Lenguajes'], fontsize=10)
    ax4.set_yticklabels(['Semestre', 'Lenguajes'], fontsize=10)
    plt.colorbar(im, ax=ax4)
    plt.title('GRÁFICO 4: Matriz de Correlación', 
              fontsize=12, fontweight='bold')

    # GRÁFICO 5: Residuos (diferencia entre valor real y predicho)
    ax5 = plt.subplot(2, 3, 5)
    predicciones = p(df['Semestre'])
    residuos = df['Lenguajes'] - predicciones
    
    plt.scatter(predicciones, residuos, alpha=0.6, s=80, 
                color='purple', edgecolors='black')
    plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
    plt.xlabel('Valores Predichos', fontsize=11, fontweight='bold')
    plt.ylabel('Residuos', fontsize=11, fontweight='bold')
    plt.title('GRÁFICO 5: Análisis de Residuos\n(Validación del modelo lineal)', 
              fontsize=12, fontweight='bold')
    plt.grid(True, alpha=0.3)

    # GRÁFICO 6: Resumen de resultados
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    if p_valor < alpha:
        resultado = "SE RECHAZA H₀\n(Correlación significativa)"
        color_resultado = 'lightgreen'
    else:
        resultado = "NO SE RECHAZA H₀\n(Sin correlación significativa)"
        color_resultado = 'lightcoral'
    
    # Formatear p-valor para el resumen
    if p_valor < 0.0001:
        p_valor_texto = f"{p_valor:.4e}"
        p_nota = " (p < 0.0001)"
    else:
        p_valor_texto = f"{p_valor:.6f}"
        p_nota = ""
    
    resumen_texto = f"""
    RESULTADOS - CORRELACIÓN DE PEARSON
    {'='*48}
    
    Datos:
      • Total de observaciones: {len(df)}
      • Semestres analizados: 1 a 8
      • Rango de lenguajes: [{df['Lenguajes'].min()} - {df['Lenguajes'].max()}]
    
    Coeficiente de Pearson:
      • r = {coef_pearson:.4f}
      • R² = {r_cuadrado:.4f} ({r_cuadrado*100:.1f}%)
      • Valor p = {p_valor_texto}{p_nota}
      • α = 0.05
    
    Interpretación:
      • Fuerza: {fuerza}
      • Dirección: {direccion}
    
    Decisión:
      • {resultado}
    
    Conclusión:
      {'Existe una relación lineal' if p_valor < alpha else 'No hay evidencia de relación'}
      {fuerza.lower() if p_valor < alpha else ''}
      {'entre semestres cursados y' if p_valor < alpha else 'lineal significativa entre'}
      {'lenguajes conocidos.' if p_valor < alpha else 'las variables.'}
      
    Ecuación de regresión:
      Lenguajes = {z[0]:.3f} × Semestre + {z[1]:.3f}
    """
    
    ax6.text(0.05, 0.5, resumen_texto, fontsize=9, family='monospace',
             verticalalignment='center', 
             bbox=dict(boxstyle='round', facecolor=color_resultado, alpha=0.3))

    plt.suptitle('ANÁLISIS DE CORRELACIÓN DE PEARSON\nSemestres vs Lenguajes de Programación', 
                 fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Guardar gráfico
    plt.savefig('correlacion_pearson.png', dpi=300, bbox_inches='tight')
    print("\n✓ Gráficos guardados como 'correlacion_pearson.png'")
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