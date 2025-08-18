# app.py
from flask import Flask, render_template, request, jsonify
import numpy as np
import matplotlib.pyplot as plt
import io
import base64
from typing import List, Dict, Any

# Flask app initialization
app = Flask(__name__)


# Data models
class Problem:
    def __init__(self, data: Dict[str, Any]):
        self.problem_type = data['problemType']
        self.objective_function = np.array(data['objectiveFunction'], dtype=float)
        self.constraints = data['constraints']
        self.method = data['method']
        self.m_value = data.get('mValue', 1000)
        self.num_variables = len(self.objective_function)
        self.num_constraints = len(self.constraints)
    
    def has_artificial_variables_needed(self):
        """Verifica si el problema necesita variables artificiales"""
        for constraint in self.constraints:
            if constraint['operator'] in ['>=', '=']:
                return True
        return False


def get_variable_names(problem: Problem, include_artificial=True):
    """Genera los nombres de todas las variables del problema"""
    var_names = [f"x{i+1}" for i in range(problem.num_variables)]
    
    s_count = 1
    e_count = 1
    a_count = 1
    
    for constraint in problem.constraints:
        if constraint['operator'] == '<=':
            var_names.append(f's{s_count}')
            s_count += 1
        elif constraint['operator'] == '>=':
            var_names.append(f'e{e_count}')
            if include_artificial:
                var_names.append(f'a{a_count}')
            e_count += 1
            a_count += 1
        elif constraint['operator'] == '=':
            if include_artificial:
                var_names.append(f'a{a_count}')
            a_count += 1
    
    return var_names


def get_initial_basic_variables(problem: Problem):
    """Obtiene las variables básicas iniciales"""
    basic_vars = []
    s_count = 1
    a_count = 1
    
    for constraint in problem.constraints:
        if constraint['operator'] == '<=':
            basic_vars.append(f's{s_count}')
            s_count += 1
        elif constraint['operator'] == '>=':
            basic_vars.append(f'a{a_count}')
            a_count += 1
        elif constraint['operator'] == '=':
            basic_vars.append(f'a{a_count}')
            a_count += 1
    
    return basic_vars


def to_standard_form_basic_simplex(problem: Problem):
    """Conversión a forma estándar para Simplex básico (solo <=)"""
    num_vars = problem.num_variables
    num_constraints = problem.num_constraints
    
    # Verificar que solo hay restricciones <=
    for i, constraint in enumerate(problem.constraints):
        if constraint['operator'] != '<=':
            raise ValueError(f"Simplex básico solo acepta <=. Restricción {i+1}: {constraint['operator']}")
    
    # Matriz A con variables de holgura
    A = np.zeros((num_constraints, num_vars + num_constraints))
    b = np.zeros(num_constraints)
    
    # Llenar matriz
    for i, constraint in enumerate(problem.constraints):
        A[i, :num_vars] = constraint['coefficients']
        A[i, num_vars + i] = 1  # Variable de holgura
        b[i] = constraint['rhs']
    
    # Función objetivo
    c = problem.objective_function.copy()
    if problem.problem_type == 'maximize':
        c = -c
    
    # Construir tableau
    total_vars = num_vars + num_constraints
    tableau = np.zeros((num_constraints + 1, total_vars + 1))
    
    # Fila Z
    tableau[0, :num_vars] = c
    tableau[0, num_vars:total_vars] = 0  # Variables de holgura tienen coef 0
    tableau[0, -1] = 0
    
    # Filas de restricciones
    tableau[1:, :-1] = A
    tableau[1:, -1] = b
    
    # Variables básicas iniciales (índices de variables de holgura)
    basic_vars_indices = list(range(num_vars, total_vars))
    
    return tableau, basic_vars_indices


def to_standard_form_with_artificials(problem: Problem):
    """Conversión a forma estándar para métodos que usan variables artificiales"""
    num_vars = problem.num_variables
    num_con = problem.num_constraints
    
    # Función objetivo
    c = problem.objective_function.copy()
    if problem.problem_type == 'maximize':
        c = -c
    
    # Contar variables auxiliares
    slack_vars = 0
    surplus_vars = 0
    artificial_vars = 0
    
    for constraint in problem.constraints:
        if constraint['operator'] == '<=':
            slack_vars += 1
        elif constraint['operator'] == '>=':
            surplus_vars += 1
            artificial_vars += 1
        elif constraint['operator'] == '=':
            artificial_vars += 1
    
    total_aux_vars = slack_vars + surplus_vars + artificial_vars

    # Matriz A
    A = np.zeros((num_con, num_vars + total_aux_vars))
    b = np.zeros(num_con)

    s_count, e_count, a_count = 0, 0, 0
    artificial_columns = []
    basic_vars_indices = []
    
    for i, constraint in enumerate(problem.constraints):
        A[i, :num_vars] = constraint['coefficients']
        b[i] = constraint['rhs']
        
        if constraint['operator'] == '<=':
            A[i, num_vars + s_count] = 1
            basic_vars_indices.append(num_vars + s_count)
            s_count += 1
        elif constraint['operator'] == '>=':
            A[i, num_vars + slack_vars + e_count] = -1  # Variable de exceso
            A[i, num_vars + slack_vars + surplus_vars + a_count] = 1  # Variable artificial
            artificial_col = num_vars + slack_vars + surplus_vars + a_count
            artificial_columns.append(artificial_col)
            basic_vars_indices.append(artificial_col)
            e_count += 1
            a_count += 1
        elif constraint['operator'] == '=':
            A[i, num_vars + slack_vars + surplus_vars + a_count] = 1  # Variable artificial
            artificial_col = num_vars + slack_vars + surplus_vars + a_count
            artificial_columns.append(artificial_col)
            basic_vars_indices.append(artificial_col)
            a_count += 1
    
    # Construir tableau
    tableau = np.zeros((num_con + 1, num_vars + total_aux_vars + 1))
    
    # Fila Z inicial
    tableau[0, :num_vars] = c
    tableau[0, num_vars:num_vars + total_aux_vars] = 0
    tableau[0, -1] = 0
    
    # Filas de restricciones
    tableau[1:, :-1] = A
    tableau[1:, -1] = b
    
    return tableau, artificial_columns, basic_vars_indices


# --- Solver Methods ---
def solve_graphical(problem: Problem):
    if problem.num_variables != 2:
        return jsonify({"error": "El método gráfico solo funciona con 2 variables."}), 400
    
    x = np.linspace(0, 1000, 400)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_title("Región Factible y Solución Óptima")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvline(0, color='black', linewidth=0.5)
    
    constraints = problem.constraints
    
    # Graficar restricciones
    for i, c in enumerate(constraints):
        a1, a2 = c['coefficients']
        b = c['rhs']
        
        if a2 != 0:
            y = (b - a1 * x) / a2
            ax.plot(x, y, label=f'Restricción {i+1}: {a1}x₁ + {a2}x₂ {c["operator"]} {b}')
        elif a1 != 0:
            ax.axvline(x=b/a1, label=f'Restricción {i+1}: {a1}x₁ {c["operator"]} {b}')
    
    # Encontrar intersecciones (vértices potenciales)
    vertices = []
    
    # Intersección con ejes
    vertices.append(np.array([0, 0]))
    
    # Intersecciones de restricciones con los ejes
    for c in constraints:
        a1, a2 = c['coefficients']
        b = c['rhs']
        
        # Intersección con eje x (y=0)
        if a1 != 0:
            x_int = b / a1
            if x_int >= 0:
                vertices.append(np.array([x_int, 0]))
        
        # Intersección con eje y (x=0)
        if a2 != 0:
            y_int = b / a2
            if y_int >= 0:
                vertices.append(np.array([0, y_int]))
    
    # Intersecciones entre restricciones
    for i in range(len(constraints)):
        for j in range(i + 1, len(constraints)):
            c1 = constraints[i]
            c2 = constraints[j]
            
            A_mat = np.array([c1['coefficients'], c2['coefficients']])
            b_vec = np.array([c1['rhs'], c2['rhs']])
            
            try:
                if np.linalg.det(A_mat) != 0:
                    intersection = np.linalg.solve(A_mat, b_vec)
                    vertices.append(intersection)
            except np.linalg.LinAlgError:
                continue

    # Filtrar vértices factibles
    feasible_vertices = []
    for vertex in vertices:
        if vertex[0] >= -1e-6 and vertex[1] >= -1e-6:  # No negatividad
            is_feasible = True
            for c in constraints:
                val = c['coefficients'][0] * vertex[0] + c['coefficients'][1] * vertex[1]
                if c['operator'] == '<=' and val > c['rhs'] + 1e-6:
                    is_feasible = False
                    break
                elif c['operator'] == '>=' and val < c['rhs'] - 1e-6:
                    is_feasible = False
                    break
                elif c['operator'] == '=' and abs(val - c['rhs']) > 1e-6:
                    is_feasible = False
                    break
            if is_feasible:
                feasible_vertices.append(vertex)
    
    # Eliminar duplicados
    unique_vertices = []
    for v in feasible_vertices:
        is_duplicate = False
        for uv in unique_vertices:
            if np.linalg.norm(v - uv) < 1e-6:
                is_duplicate = True
                break
        if not is_duplicate:
            unique_vertices.append(v)
    
    feasible_vertices = unique_vertices
    
    # Encontrar solución óptima
    optimal_point = None
    best_value = np.inf if problem.problem_type == 'minimize' else -np.inf
    
    for v in feasible_vertices:
        val = problem.objective_function[0] * v[0] + problem.objective_function[1] * v[1]
        if problem.problem_type == 'maximize':
            if val > best_value:
                best_value = val
                optimal_point = v
        else:
            if val < best_value:
                best_value = val
                optimal_point = v
    
    # Graficar región factible
    if len(feasible_vertices) > 2:
        # Ordenar vértices para formar un polígono
        center = np.mean(feasible_vertices, axis=0)
        angles = np.arctan2([v[1] - center[1] for v in feasible_vertices], 
                           [v[0] - center[0] for v in feasible_vertices])
        sorted_vertices = [feasible_vertices[i] for i in np.argsort(angles)]
        
        poly_x = [v[0] for v in sorted_vertices] + [sorted_vertices[0][0]]
        poly_y = [v[1] for v in sorted_vertices] + [sorted_vertices[0][1]]
        ax.fill(poly_x, poly_y, alpha=0.3, color='lightblue', label='Región Factible')
    
    # Marcar vértices factibles
    for i, v in enumerate(feasible_vertices):
        ax.plot(v[0], v[1], 'bo', markersize=8)
        ax.annotate(f'({v[0]:.2f}, {v[1]:.2f})', (v[0], v[1]), 
                   xytext=(5, 5), textcoords='offset points')
    
    # Marcar solución óptima
    if optimal_point is not None:
        ax.plot(optimal_point[0], optimal_point[1], 'ro', markersize=12, 
               label=f"Solución Óptima: ({optimal_point[0]:.2f}, {optimal_point[1]:.2f})")
    
    # Ajustar límites del gráfico
    if feasible_vertices:
        max_x = max(v[0] for v in feasible_vertices) * 1.2
        max_y = max(v[1] for v in feasible_vertices) * 1.2
        ax.set_xlim(-max_x*0.1, max_x)
        ax.set_ylim(-max_y*0.1, max_y)
    
    ax.legend()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=300, bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close(fig)
    
    return jsonify({
        "type": "graph",
        "graph_data": img_base64,
        "optimalSolution": {
            "x1": float(optimal_point[0]) if optimal_point is not None else 0,
            "x2": float(optimal_point[1]) if optimal_point is not None else 0,
            "value": float(best_value) if optimal_point is not None else 0
        }
    })


def solve_simplex(problem: Problem):
    """Método Simplex básico - solo restricciones <="""
    
    # Verificar restricciones
    if problem.has_artificial_variables_needed():
        problematic_constraints = []
        for i, constraint in enumerate(problem.constraints):
            if constraint['operator'] in ['>=', '=']:
                problematic_constraints.append(f"Restricción {i+1}: operador '{constraint['operator']}'")
        
        return jsonify({
            "error": f"El método Simplex básico solo acepta restricciones ≤. "
                    f"Restricciones problemáticas: {', '.join(problematic_constraints)}. "
                    f"Use el método Big M para manejar restricciones ≥ o =."
        }), 400
    
    try:
        tableau, basic_vars_indices = to_standard_form_basic_simplex(problem)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    
    var_names = get_variable_names(problem, include_artificial=False)
    basic_vars_names = [var_names[i] for i in basic_vars_indices]
    
    iterations = []
    iteration_count = 0
    max_iterations = 100
    
    # Tableau inicial
    tableau_display = create_tableau_display(tableau, basic_vars_names, var_names)
    iterations.append({
        "title": "Tableau Inicial (Método Simplex)",
        "tableau": tableau_display
    })
    
    while iteration_count < max_iterations:
        # Test de optimalidad
        z_coefficients = tableau[0, :-1]
        
        # Encontrar coeficiente más negativo
        entering_col = -1
        min_coeff = -1e-10
        
        for j in range(len(z_coefficients)):
            if z_coefficients[j] < min_coeff:
                min_coeff = z_coefficients[j]
                entering_col = j
        
        if entering_col == -1:
            # Solución óptima encontrada
            break
        
        # Test de razón mínima
        pivot_column = tableau[1:, entering_col]
        rhs = tableau[1:, -1]
        
        ratios = []
        leaving_row = -1
        min_ratio = float('inf')
        
        for i in range(len(pivot_column)):
            if pivot_column[i] > 1e-10:
                ratio = rhs[i] / pivot_column[i]
                ratios.append(ratio)
                if ratio >= 0 and ratio < min_ratio:
                    min_ratio = ratio
                    leaving_row = i + 1  # +1 por la fila Z
            else:
                ratios.append(None)
        
        if leaving_row == -1:
            return jsonify({"error": "Problema no acotado (unbounded)."}), 400
        
        # Elemento pivote
        pivot_element = tableau[leaving_row, entering_col]
        entering_var = var_names[entering_col]
        leaving_var = basic_vars_names[leaving_row - 1]
        
        # Operaciones de pivoteo
        # Normalizar fila pivote
        tableau[leaving_row, :] /= pivot_element
        
        # Hacer ceros en la columna pivote
        for i in range(tableau.shape[0]):
            if i != leaving_row and abs(tableau[i, entering_col]) > 1e-10:
                factor = tableau[i, entering_col]
                tableau[i, :] -= factor * tableau[leaving_row, :]
        
        # Actualizar variable básica
        basic_vars_names[leaving_row - 1] = entering_var
        basic_vars_indices[leaving_row - 1] = entering_col
        
        iteration_count += 1
        
        # Crear tableau para mostrar
        tableau_display = create_tableau_display(tableau, basic_vars_names, var_names)
        iterations.append({
            "title": f"Iteración {iteration_count}",
            "pivot_element": f"{pivot_element:.3f}",
            "entering_variable": entering_var,
            "leaving_variable": leaving_var,
            "ratios": [f"{r:.3f}" if r is not None else "∞" for r in ratios],
            "tableau": tableau_display
        })
    
    if iteration_count >= max_iterations:
        return jsonify({"error": "Se alcanzó el máximo número de iteraciones."}), 400
    
    # Extraer solución
    solution = {}
    for i, var_name in enumerate(var_names):
        if var_name in basic_vars_names:
            row_index = basic_vars_names.index(var_name)
            solution[var_name] = float(tableau[row_index + 1, -1])
        else:
            solution[var_name] = 0.0
    
    optimal_value = float(tableau[0, -1])
    if problem.problem_type == 'maximize':
        optimal_value = -optimal_value
    
    return jsonify({
        "type": "tableau",
        "iterations": iterations,
        "optimalSolution": {
            "x1": solution.get('x1', 0),
            "x2": solution.get('x2', 0),
            "value": optimal_value,
            "all_variables": solution
        }
    })


def solve_bigM(problem: Problem):
    """Método Big M - maneja todos los tipos de restricciones"""
    
    try:
        tableau, artificial_columns, basic_vars_indices = to_standard_form_with_artificials(problem)
    except Exception as e:
        return jsonify({"error": f"Error en conversión: {str(e)}"}), 400
    
    var_names = get_variable_names(problem, include_artificial=True)
    basic_vars_names = [var_names[i] for i in basic_vars_indices]
    
    # Aplicar penalización Big M
    M = problem.m_value if problem.problem_type == 'minimize' else -problem.m_value
    
    # Penalizar variables artificiales en la función objetivo
    for art_col in artificial_columns:
        tableau[0, art_col] = M
    
    # Eliminar variables artificiales de la función objetivo
    for i, basic_var_idx in enumerate(basic_vars_indices):
        if basic_var_idx in artificial_columns:
            # Restar M veces la fila de la restricción de la fila Z
            tableau[0, :] -= M * tableau[i + 1, :]
    
    iterations = []
    iteration_count = 0
    max_iterations = 100
    
    # Tableau inicial
    tableau_display = create_tableau_display(tableau, basic_vars_names, var_names)
    iterations.append({
        "title": "Tableau Inicial (Método Big M)",
        "m_value": problem.m_value,
        "tableau": tableau_display
    })
    
    while iteration_count < max_iterations:
        # Test de optimalidad
        z_coefficients = tableau[0, :-1]
        
        entering_col = -1
        min_coeff = -1e-10
        
        for j in range(len(z_coefficients)):
            if z_coefficients[j] < min_coeff:
                min_coeff = z_coefficients[j]
                entering_col = j
        
        if entering_col == -1:
            break
        
        # Test de razón mínima
        pivot_column = tableau[1:, entering_col]
        rhs = tableau[1:, -1]
        
        ratios = []
        leaving_row = -1
        min_ratio = float('inf')
        
        for i in range(len(pivot_column)):
            if pivot_column[i] > 1e-10:
                ratio = rhs[i] / pivot_column[i]
                ratios.append(ratio)
                if ratio >= 0 and ratio < min_ratio:
                    min_ratio = ratio
                    leaving_row = i + 1
            else:
                ratios.append(None)
        
        if leaving_row == -1:
            return jsonify({"error": "Problema no acotado."}), 400
        
        pivot_element = tableau[leaving_row, entering_col]
        entering_var = var_names[entering_col]
        leaving_var = basic_vars_names[leaving_row - 1]
        
        # Operaciones de pivoteo
        tableau[leaving_row, :] /= pivot_element
        
        for i in range(tableau.shape[0]):
            if i != leaving_row and abs(tableau[i, entering_col]) > 1e-10:
                factor = tableau[i, entering_col]
                tableau[i, :] -= factor * tableau[leaving_row, :]
        
        # Actualizar variables básicas
        basic_vars_names[leaving_row - 1] = entering_var
        basic_vars_indices[leaving_row - 1] = entering_col
        
        iteration_count += 1
        
        tableau_display = create_tableau_display(tableau, basic_vars_names, var_names)
        iterations.append({
            "title": f"Iteración {iteration_count}",
            "pivot_element": f"{pivot_element:.3f}",
            "entering_variable": entering_var,
            "leaving_variable": leaving_var,
            "ratios": [f"{r:.3f}" if r is not None else "∞" for r in ratios],
            "tableau": tableau_display
        })
    
    if iteration_count >= max_iterations:
        return jsonify({"error": "Se alcanzó el máximo número de iteraciones."}), 400
    
    # Verificar factibilidad
    for i, var_idx in enumerate(basic_vars_indices):
        if var_idx in artificial_columns:
            if abs(tableau[i + 1, -1]) > 1e-6:
                return jsonify({"error": "El problema no tiene solución factible."}), 400
    
    # Extraer solución
    solution = {}
    for i, var_name in enumerate(var_names):
        if var_name in basic_vars_names:
            row_index = basic_vars_names.index(var_name)
            solution[var_name] = float(tableau[row_index + 1, -1])
        else:
            solution[var_name] = 0.0
    
    optimal_value = float(tableau[0, -1])
    if problem.problem_type == 'maximize':
        optimal_value = -optimal_value
    
    return jsonify({
        "type": "tableau",
        "iterations": iterations,
        "optimalSolution": {
            "x1": solution.get('x1', 0),
            "x2": solution.get('x2', 0),
            "value": optimal_value,
            "all_variables": solution
        }
    })


def solve_twoPhase(problem: Problem):
    """Método de Dos Fases - implementación corregida"""
    
    if not problem.has_artificial_variables_needed():
        return jsonify({
            "error": "El método de Dos Fases no es necesario para este problema. "
                    "Use Simplex básico para problemas con solo restricciones ≤."
        }), 400
    
    try:
        tableau, artificial_columns, basic_vars_indices = to_standard_form_with_artificials(problem)
    except Exception as e:
        return jsonify({"error": f"Error en conversión: {str(e)}"}), 400
    
    var_names = get_variable_names(problem, include_artificial=True)
    basic_vars_names = [var_names[i] for i in basic_vars_indices]
    
    # FASE I: Minimizar suma de variables artificiales
    # Guardar función objetivo original
    original_z_row = tableau[0, :].copy()
    
    # Nueva función objetivo: minimizar suma de artificiales
    tableau[0, :] = 0
    for art_col in artificial_columns:
        tableau[0, art_col] = 1
    
    # Eliminar variables artificiales de la función objetivo auxiliar
    # Solo restar las filas donde las variables artificiales están en la base
    for i, var_idx in enumerate(basic_vars_indices):
        if var_idx in artificial_columns:
            tableau[0, :] -= tableau[i + 1, :]
    
    iterations = []
    phase1_iterations = 0
    max_iterations = 100
    
    tableau_display = create_tableau_display(tableau, basic_vars_names, var_names)
    iterations.append({
        "title": "Fase I - Tableau Inicial",
        "phase": 1,
        "tableau": tableau_display
    })
    
    # Resolver Fase I
    while phase1_iterations < max_iterations:
        z_coefficients = tableau[0, :-1]
        
        entering_col = -1
        min_coeff = -1e-10
        
        for j in range(len(z_coefficients)):
            if z_coefficients[j] < min_coeff:
                min_coeff = z_coefficients[j]
                entering_col = j
        
        if entering_col == -1:
            break
        
        # Test de razón mínima
        pivot_column = tableau[1:, entering_col]
        rhs = tableau[1:, -1]
        
        ratios = []
        leaving_row = -1
        min_ratio = float('inf')
        
        for i in range(len(pivot_column)):
            if pivot_column[i] > 1e-10:
                ratio = rhs[i] / pivot_column[i]
                ratios.append(ratio)
                if ratio >= 0 and ratio < min_ratio:
                    min_ratio = ratio
                    leaving_row = i + 1
            else:
                ratios.append(None)
        
        if leaving_row == -1:
            return jsonify({"error": "Problema no factible en Fase I."}), 400
        
        # Pivoteo
        pivot_element = tableau[leaving_row, entering_col]
        tableau[leaving_row, :] /= pivot_element
        
        for i in range(tableau.shape[0]):
            if i != leaving_row and abs(tableau[i, entering_col]) > 1e-10:
                factor = tableau[i, entering_col]
                tableau[i, :] -= factor * tableau[leaving_row, :]
        
        # Actualizar variables básicas
        entering_var = var_names[entering_col]
        leaving_var = basic_vars_names[leaving_row - 1]
        basic_vars_names[leaving_row - 1] = entering_var
        basic_vars_indices[leaving_row - 1] = entering_col
        
        phase1_iterations += 1
        
        tableau_display = create_tableau_display(tableau, basic_vars_names, var_names)
        iterations.append({
            "title": f"Fase I - Iteración {phase1_iterations}",
            "phase": 1,
            "entering_variable": entering_var,
            "leaving_variable": leaving_var,
            "pivot_element": f"{pivot_element:.3f}",
            "ratios": [f"{r:.3f}" if r is not None else "∞" for r in ratios],
            "tableau": tableau_display
        })
    
    # Verificar factibilidad - el valor óptimo de la Fase I debe ser 0
    if abs(tableau[0, -1]) > 1e-6:
        return jsonify({"error": "El problema no tiene solución factible."}), 400
    
    # Verificar si hay variables artificiales en la base con valor positivo
    artificial_in_basis = []
    for i, var_idx in enumerate(basic_vars_indices):
        if var_idx in artificial_columns and abs(tableau[i + 1, -1]) > 1e-6:
            artificial_in_basis.append((i, var_idx))
    
    if artificial_in_basis:
        return jsonify({"error": "El problema no tiene solución factible. Variables artificiales con valor positivo en la solución óptima de Fase I."}), 400
    
    # FASE II: Preparar tableau para la función objetivo original
    
    # Paso 1: Restaurar función objetivo original
    tableau[0, :] = original_z_row
    
    # Paso 2: Eliminar columnas de variables artificiales del tableau
    # Identificar columnas que no son artificiales
    non_artificial_cols = []
    for j in range(tableau.shape[1] - 1):  # -1 para excluir RHS
        if j not in artificial_columns:
            non_artificial_cols.append(j)
    non_artificial_cols.append(tableau.shape[1] - 1)  # Agregar RHS
    
    # Crear nuevo tableau sin variables artificiales
    new_tableau = tableau[:, non_artificial_cols]
    
    # Actualizar nombres de variables y índices básicos
    new_var_names = [var_names[j] for j in range(len(var_names)) if j not in artificial_columns]
    
    # Mapear índices antiguos a nuevos
    old_to_new_index = {}
    new_index = 0
    for old_index in range(len(var_names)):
        if old_index not in artificial_columns:
            old_to_new_index[old_index] = new_index
            new_index += 1
    
    # Actualizar índices de variables básicas
    new_basic_vars_indices = []
    new_basic_vars_names = []
    
    for i, old_var_idx in enumerate(basic_vars_indices):
        if old_var_idx not in artificial_columns:
            new_var_idx = old_to_new_index[old_var_idx]
            new_basic_vars_indices.append(new_var_idx)
            new_basic_vars_names.append(new_var_names[new_var_idx])
        else:
            # Variable artificial en la base - esto no debería pasar si la Fase I fue correcta
            # pero si pasa, el problema no es factible
            return jsonify({"error": "Error interno: variable artificial en la base al inicio de Fase II."}), 500
    
    # Paso 3: Hacer que las variables básicas tengan coeficiente 0 en la función objetivo
    for i, var_idx in enumerate(new_basic_vars_indices):
        if abs(new_tableau[0, var_idx]) > 1e-10:
            # Restar coef * fila_de_restricción de la fila Z
            coeff = new_tableau[0, var_idx]
            new_tableau[0, :] -= coeff * new_tableau[i + 1, :]
    
    # Actualizar variables para la Fase II
    tableau = new_tableau
    var_names = new_var_names
    basic_vars_indices = new_basic_vars_indices
    basic_vars_names = new_basic_vars_names
    
    tableau_display = create_tableau_display(tableau, basic_vars_names, var_names)
    iterations.append({
        "title": "Fase II - Tableau Inicial (sin variables artificiales)",
        "phase": 2,
        "tableau": tableau_display
    })
    
    # Resolver Fase II
    phase2_iterations = 0
    while phase2_iterations < max_iterations:
        z_coefficients = tableau[0, :-1]
        
        entering_col = -1
        min_coeff = -1e-10
        
        for j in range(len(z_coefficients)):
            if z_coefficients[j] < min_coeff:
                min_coeff = z_coefficients[j]
                entering_col = j
        
        if entering_col == -1:
            break
        
        # Test de razón mínima
        pivot_column = tableau[1:, entering_col]
        rhs = tableau[1:, -1]
        
        ratios = []
        leaving_row = -1
        min_ratio = float('inf')
        
        for i in range(len(pivot_column)):
            if pivot_column[i] > 1e-10:
                ratio = rhs[i] / pivot_column[i]
                ratios.append(ratio)
                if ratio >= 0 and ratio < min_ratio:
                    min_ratio = ratio
                    leaving_row = i + 1
            else:
                ratios.append(None)
        
        if leaving_row == -1:
            return jsonify({"error": "Problema no acotado en Fase II."}), 400
        
        # Pivoteo
        pivot_element = tableau[leaving_row, entering_col]
        tableau[leaving_row, :] /= pivot_element
        
        for i in range(tableau.shape[0]):
            if i != leaving_row and abs(tableau[i, entering_col]) > 1e-10:
                factor = tableau[i, entering_col]
                tableau[i, :] -= factor * tableau[leaving_row, :]
        
        # Actualizar variables básicas
        entering_var = var_names[entering_col]
        leaving_var = basic_vars_names[leaving_row - 1]
        basic_vars_names[leaving_row - 1] = entering_var
        basic_vars_indices[leaving_row - 1] = entering_col
        
        phase2_iterations += 1
        
        tableau_display = create_tableau_display(tableau, basic_vars_names, var_names)
        iterations.append({
            "title": f"Fase II - Iteración {phase2_iterations}",
            "phase": 2,
            "entering_variable": entering_var,
            "leaving_variable": leaving_var,
            "pivot_element": f"{pivot_element:.3f}",
            "ratios": [f"{r:.3f}" if r is not None else "∞" for r in ratios],
            "tableau": tableau_display
        })
    
    if phase1_iterations + phase2_iterations >= max_iterations:
        return jsonify({"error": "Se alcanzó el máximo número de iteraciones."}), 400
    
    # Extraer solución
    solution = {}
    for i, var_name in enumerate(var_names):
        if var_name in basic_vars_names:
            row_index = basic_vars_names.index(var_name)
            solution[var_name] = float(tableau[row_index + 1, -1])
        else:
            solution[var_name] = 0.0
    
    optimal_value = float(tableau[0, -1])
    if problem.problem_type == 'maximize':
        optimal_value = -optimal_value
    
    return jsonify({
        "type": "tableau",
        "iterations": iterations,   
        "optimalSolution": {
            "x1": solution.get('x1', 0),
            "x2": solution.get('x2', 0),
            "value": optimal_value,
            "all_variables": solution
        }
    })

def create_tableau_display(tableau, basic_vars_names, var_names):
    """Crea la representación del tableau para mostrar"""
    tableau_display = [["VB", "Z"] + var_names + ["RHS"]]
    
    # Fila Z
    tableau_display.append(["Z", "1"] + [f"{val:.3f}" for val in tableau[0, :-1]] + [f"{tableau[0, -1]:.3f}"])
    
    # Filas de restricciones
    for i, row in enumerate(tableau[1:]):
        tableau_display.append([basic_vars_names[i], "0"] + [f"{val:.3f}" for val in row[:-1]] + [f"{row[-1]:.3f}"])
    
    return tableau_display


def determine_best_method(problem: Problem):
    """Determina el mejor método basado en las restricciones"""
    has_ge_or_eq = problem.has_artificial_variables_needed()
    
    if not has_ge_or_eq:
        return "simplex"
    else:
        # Para restricciones >= o =, sugerir Big M por defecto
        return "bigM"


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/solve', methods=['POST'])
def solve():
    try:
        data = request.get_json()
        
        # Validar datos de entrada
        if not data:
            return jsonify({"error": "No se recibieron datos."}), 400
        
        problem = Problem(data)
        
        # Validaciones básicas
        if problem.num_variables <= 0:
            return jsonify({"error": "Debe haber al menos una variable."}), 400
        
        if problem.num_constraints <= 0:
            return jsonify({"error": "Debe haber al menos una restricción."}), 400
        
        # Verificar que todas las RHS sean no negativas
        for i, constraint in enumerate(problem.constraints):
            if constraint['rhs'] < 0:
                return jsonify({"error": f"La restricción {i+1} tiene RHS negativo. "
                                        f"Multiplique por -1 para convertirla."}), 400
        
        # Sugerir método apropiado si es necesario
        suggested_method = determine_best_method(problem)
        if problem.method != suggested_method and problem.method == 'simplex' and problem.has_artificial_variables_needed():
            constraint_types = []
            for i, constraint in enumerate(problem.constraints):
                if constraint['operator'] in ['>=', '=']:
                    constraint_types.append(f"Restricción {i+1}: {constraint['operator']}")
            
            return jsonify({
                "error": f"El método Simplex básico no puede manejar las siguientes restricciones: "
                        f"{', '.join(constraint_types)}. "
                        f"Método sugerido: Big M",
                "suggested_method": "bigM"
            }), 400
        
        # Resolver según el método seleccionado
        if problem.method == 'graphical':
            return solve_graphical(problem)
        elif problem.method == 'simplex':
            return solve_simplex(problem)
        elif problem.method == 'bigM':
            return solve_bigM(problem)
        elif problem.method == 'twoPhase':
            return solve_twoPhase(problem)
        else:
            return jsonify({"error": "Método de resolución no válido"}), 400
            
    except KeyError as e:
        return jsonify({"error": f"Campo faltante en los datos: {str(e)}"}), 400
    except ValueError as e:
        return jsonify({"error": f"Error en los datos: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": f"Error interno: {str(e)}"}), 500

@app.route('/suggest-method', methods=['POST'])
def suggest_method():
    """Endpoint para sugerir el método más apropiado"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No se recibieron datos."}), 400
        
        problem = Problem(data)
        suggested = determine_best_method(problem)
        
        method_info = {
            "simplex": {
                "name": "Simplex Básico",
                "description": "Para problemas con solo restricciones ≤",
                "suitable": not problem.has_artificial_variables_needed()
            },
            "bigM": {
                "name": "Big M",
                "description": "Para problemas con restricciones ≤, ≥, o =",
                "suitable": True
            },
            "twoPhase": {
                "name": "Dos Fases",
                "description": "Alternativa a Big M para restricciones ≥ o =",
                "suitable": problem.has_artificial_variables_needed()
            }
        }
        
        return jsonify({
            "suggested_method": suggested,
            "method_info": method_info,
            "has_artificial_variables": problem.has_artificial_variables_needed()
        })
        
    except Exception as e:
        return jsonify({"error": f"Error: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(debug=True)