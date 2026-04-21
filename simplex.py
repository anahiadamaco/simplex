import numpy as np
import pandas as pd

def imprimir_tabla(tabla, variables, bases, iteracion):
    print(f"\nITERACIÓN {iteracion}")
    df = pd.DataFrame(tabla, columns=variables + ['b'])
    df.insert(0, 'Base', ['Z'] + bases)
    print(df.round(4).to_string(index=False))

def solucionar_gran_m():
    print("--- Simplex: Método de la Gran M ---")
    
    # 1. Datos del problema
    # Para tu ejercicio: Minimizar 0.12x1 + 0.15x2
    n_vars = int(input("Número de variables de decisión: "))
    n_restr = int(input("Número de restricciones: "))
    
    print("\nCoeficientes de la función objetivo (separados por espacio):")
    c_orig = [float(x) for x in input().split()]
    
    # M es un número muy grande para penalizar variables artificiales
    M = 1000000 
    
    # 2. Construcción de la tabla aumentada
    # Variables: x (decisión), e (exceso), a (artificial)
    A = []
    b = []
    for i in range(n_restr):
        print(f"Restricción {i+1} (ej: 60 60 300):")
        datos = [float(x) for x in input().split()]
        A.append(datos[:-1])
        b.append(datos[-1])

    # Nombres de variables para la tabla
    vars_x = [f"x{i+1}" for i in range(n_vars)]
    vars_e = [f"e{i+1}" for i in range(n_restr)]
    vars_a = [f"a{i+1}" for i in range(n_restr)]
    todas_vars = vars_x + vars_e + vars_a
    
    # Crear filas de restricciones
    filas = []
    for i in range(n_restr):
        fila = np.zeros(len(todas_vars) + 1)
        fila[:n_vars] = A[i]          # Coeficientes x
        fila[n_vars + i] = -1         # Variable de exceso (e)
        fila[n_vars + n_restr + i] = 1 # Variable artificial (a)
        fila[-1] = b[i]               # Lado b
        filas.append(fila)

    # Crear fila Z (Función Objetivo)
    # Minimizar Z = 0.12x1 + 0.15x2 + M*a1 + M*a2 + M*a3
    # En la tabla: Z - 0.12x1 - 0.15x2 - M*a1... = 0
    z_fila = np.zeros(len(todas_vars) + 1)
    z_fila[:n_vars] = c_orig
    z_fila[n_vars + n_restr : -1] = M 
    
    # Ajustar fila Z para que las variables artificiales sean básicas (hacerlas 0 en fila Z)
    for i in range(n_restr):
        z_fila -= M * filas[i]

    tabla = np.vstack([z_fila, filas])
    bases = [f"a{i+1}" for i in range(n_restr)]
    
    # 3. Algoritmo
    iteracion = 0
    while True:
        imprimir_tabla(tabla, todas_vars, bases, iteracion)
        
        # Condición de parada (Minimización: buscamos el más positivo en fila Z para entrar)
        # Nota: Aquí buscamos el valor más positivo porque armamos la fila Z como (Z - coef = 0)
        fila_z = tabla[0, :-1]
        col_pivote = np.argmax(fila_z)
        
        if fila_z[col_pivote] <= 1e-10: # Ya no hay positivos que mejoren
            break
            
        # Fila pivote (mínimo ratio)
        ratios = []
        for i in range(1, len(tabla)):
            val = tabla[i, col_pivote]
            if val > 1e-10:
                ratios.append(tabla[i, -1] / val)
            else:
                ratios.append(np.inf)
        
        fila_idx = np.argmin(ratios) + 1
        if ratios[fila_idx-1] == np.inf:
            print("Problema no acotado"); return

        # Pivotaje
        pivote = tabla[fila_idx, col_pivote]
        tabla[fila_idx] /= pivote
        for i in range(len(tabla)):
            if i != fila_idx:
                tabla[i] -= tabla[i, col_pivote] * tabla[fila_idx]
        
        bases[fila_idx-1] = todas_vars[col_pivote]
        iteracion += 1

    print("\n--- SOLUCIÓN FINAL ---")
    for i, var in enumerate(vars_x):
        val = 0
        if var in bases:
            val = tabla[bases.index(var)+1, -1]
        print(f"{var} = {round(val, 4)}")
    print(f"Costo Total Z = {round(tabla[0, -1] * -1, 4)}")

solucionar_gran_m()