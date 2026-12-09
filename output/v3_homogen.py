"""
Декларативный файл конфигурации SfePy: ЭТАП 3 (гомогенизация ячейки, вариант 3).
Согласованная треугольная сетка Delaunay с гладкой окружностью r1 и квадратом b.
Совместим с multiprocessing на Windows (без локальных замыканий внутри define).

Геометрия ячейки [0, a]^2 (Рис. 3.2):
  - Материал 1 (синий):   внешняя матрица
  - Материал 2 (розовый): центральный круг радиуса r1
  - Материал 3 (зелёный): центральный квадрат b x b внутри круга r1

Запуск из папки с файлом:
    sfepy-run --app=homogen v3_homogen.py
    sfepy-run --app=homogen v3_homogen.py -d "a=1.0,r1=0.35,b=0.32"

Результат:
    - output/v3_coefs.txt          (стандартный вывод SfePy)
    - output/v3_homog_coefs.npz    (матрица C_eff 3x3 и rho_eff для v3_plate.py)
    - output/unit_cell_v3.png      (визуализация сетки ячейки Рис. 3.2)
    - output/unit_cell_v3.vtk      (сетка ячейки для SfePy / ParaView)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.spatial import Delaunay

from sfepy.discrete.fem import Mesh, periodic as per
import sfepy.homogenization.coefs_base as cb
from sfepy.mechanics.matcoefs import stiffness_from_lame


# =============================================================================
# ПАРАМЕТРЫ МАТЕРИАЛОВ ПО УМОЛЧАНИЮ (Рис. 3.2: 1=синий, 2=розовый, 3=зелёный)
# =============================================================================
MATERIALS = {
    1: {'lam': 2.0,  'mu': 1.0, 'rho': 1.0},   # внешняя матрица (синий)
    2: {'lam': 6.0,  'mu': 3.0, 'rho': 2.0},   # круг радиуса r1 (розовый)
    3: {'lam': 12.0, 'mu': 6.0, 'rho': 3.5},   # квадрат b x b (зелёный)
}


# =============================================================================
# ЭТАП 1. ПАРАМЕТРИЧЕСКАЯ ГЕОМЕТРИЯ И СЕТКА DELAUNAY ОДНОЙ ЯЧЕЙКИ [0, a]^2
# =============================================================================

def _validate_cell_geometry(a, r1, b):
    """Проверяет геометрическую непротиворечивость параметров ячейки (Рис. 3.2)."""
    if a <= 0.0:
        raise ValueError(f'Сторона ячейки должна быть положительной, получено a={a}.')
    if not (0.0 < r1 < 0.5 * a):
        raise ValueError(f'Требуется 0 < r1 < a / 2, получено r1={r1}, a={a}.')
    if not (0.0 < b < r1 * np.sqrt(2.0)):
        raise ValueError(
            f'Квадрат b x b должен строго помещаться внутри круга r1 '
            f'(0 < b < r1 * sqrt(2) = {r1 * np.sqrt(2.0):.4g}), получено b={b}.'
        )


def _classify_cell(x, y, a, r1, b):
    """
    Возвращает номер материала (1, 2 или 3) по координатам внутри [0, a]^2 (Рис. 3.2):
      1 (синий)   — внешняя матрица
      2 (розовый) — центральный круг радиуса r1
      3 (зелёный) — центральный квадрат b x b внутри круга
    """
    cx = cy = 0.5 * a
    mat_id = np.ones_like(x, dtype=np.int32)

    in_circle = np.hypot(x - cx, y - cy) <= r1
    mat_id[in_circle] = 2

    in_square = (np.abs(x - cx) <= 0.5 * b) & (np.abs(y - cy) <= 0.5 * b)
    mat_id[in_square] = 3
    return mat_id


def _dist_to_square_boundary(pts, cx, cy, b):
    """Точное евклидово расстояние от точек pts до контура квадрата b x b."""
    dx = np.abs(pts[:, 0] - cx) - 0.5 * b
    dy = np.abs(pts[:, 1] - cy) - 0.5 * b
    outside = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
    inside = np.minimum(np.maximum(dx, dy), 0.0)
    return np.abs(outside + inside)


def _build_unit_cell_mesh(a, r1, b, h_cell):
    """
    Строит согласованную треугольную сетку Delaunay ячейки [0, a]^2:
      - равномерные согласованные узлы на всех 4 сторонах ячейки (для PeriodicBC),
      - узлы точно на контуре зелёного квадрата b x b,
      - узлы точно на окружности розового круга радиуса r1,
      - гексагональная (треугольная) россыпь внутренних узлов с фильтрацией у границ.
    """
    _validate_cell_geometry(a, r1, b)
    cx = cy = 0.5 * a
    x0, x1 = cx - 0.5 * b, cx + 0.5 * b

    # 1. Равномерные узлы на внешнем периметре [0, a]^2 (гарантия совпадения для PeriodicBC)
    n_ext = max(6, int(np.ceil(a / h_cell)))
    t_ext = np.linspace(0.0, a, n_ext + 1)
    outer = np.vstack([
        np.c_[t_ext, np.zeros_like(t_ext)],
        np.c_[np.full_like(t_ext[1:], a), t_ext[1:]],
        np.c_[t_ext[-2::-1], np.full(n_ext, a)],
        np.c_[np.zeros(n_ext - 1), t_ext[-2:0:-1]],
    ])

    # 2. Узлы на контуре зелёного квадрата b x b
    n_sq = max(4, int(np.ceil(b / h_cell)))
    t_sq = np.linspace(x0, x1, n_sq + 1)
    square = np.vstack([
        np.c_[t_sq, np.full_like(t_sq, x0)],
        np.c_[np.full_like(t_sq[1:], x1), t_sq[1:]],
        np.c_[t_sq[-2::-1], np.full(n_sq, x1)],
        np.c_[np.full(n_sq - 1, x0), t_sq[-2:0:-1]],
    ])

    # 3. Симметричное кольцо узлов на окружности радиуса r1 (кратное 4 для симметрии C_eff)
    n_circ = 4 * max(6, int(np.ceil(2.0 * np.pi * r1 / (4.0 * h_cell))))
    phi = 2.0 * np.pi * np.arange(n_circ) / n_circ
    circle = np.c_[cx + r1 * np.cos(phi), cy + r1 * np.sin(phi)]

    # 4. Внутренние узлы на треугольной (шахматной) решётке, как в 4.py
    nx = max(4, round(a / h_cell))
    ny = max(4, round(a / (h_cell * np.sqrt(3.0) / 2.0)))
    hx, hy = a / nx, a / ny
    rows = []
    for j in range(1, ny):
        if j % 2 == 0:
            x = np.linspace(0.0, a, nx + 1)[1:-1]
        else:
            x = (np.arange(nx) + 0.5) * hx
        rows.append(np.c_[x, np.full_like(x, j * hy)])
    pts = np.vstack(rows) if rows else np.empty((0, 2))

    # Отфильтровываем внутренние точки, попадающие слишком близко к любым границам
    min_d_ext = 0.55 * h_cell
    min_d_int = 0.65 * h_cell
    d_ext = np.minimum.reduce([pts[:, 0], a - pts[:, 0], pts[:, 1], a - pts[:, 1]])
    d_circ = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r1)
    d_sq = _dist_to_square_boundary(pts, cx, cy, b)
    keep = (d_ext > min_d_ext) & (d_circ > min_d_int) & (d_sq > min_d_int)
    pts = pts[keep]

    coors = np.vstack([outer, square, circle, pts])
    conn = Delaunay(coors).simplices.astype(np.int32)

    # Принудительная положительная ориентация вершин треугольников (против часовой стрелки)
    p = coors[conn]
    det = ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
           - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    conn[det < 0.0] = conn[det < 0.0][:, [0, 2, 1]]

    centers = coors[conn].mean(axis=1)
    mat_id = _classify_cell(centers[:, 0], centers[:, 1], a, r1, b)
    return coors, conn, mat_id


def _plot_unit_cell(coors, conn, mat_id, a, r1, b, fname):
    """Сохраняет схему разбиения ячейки на материалы (Рис. 3.2)."""
    cmap = ListedColormap(['#6f8ec9', '#d81b7a', '#0f9d58'])
    cx = cy = 0.5 * a
    fig, ax = plt.subplots(figsize=(5.2, 5.0), layout='constrained')
    ax.tripcolor(coors[:, 0], coors[:, 1], conn, facecolors=mat_id,
                 cmap=cmap, vmin=1, vmax=3, edgecolors='#333333', linewidth=0.15)
    ax.add_patch(plt.Circle((cx, cy), r1, fill=False, color='k', lw=0.9))
    ax.add_patch(plt.Rectangle((cx - 0.5 * b, cy - 0.5 * b), b, b,
                               fill=False, color='k', lw=0.9))
    ax.set_aspect('equal')
    ax.set_xlim(0.0, a)
    ax.set_ylim(0.0, a)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'Ячейка (Рис. 3.2, Delaunay): a={a}, r1={r1}, b={b}')
    fig.savefig(fname, dpi=150)
    plt.close(fig)


# =============================================================================
# ХУК СОХРАНЕНИЯ КОЭФФИЦИЕНТОВ (на верхнем уровне модуля для pickle)
# =============================================================================

def _save_coefs_hook(problem):
    """Сохраняет вычисленные эффективные параметры C_eff и rho_eff в .npz."""
    out = []
    yield problem, out

    D_eff = out[-1].D.copy()
    conf = problem.conf
    npz_path = os.path.join(conf.output_dir, 'v3_homog_coefs.npz')
    np.savez(
        npz_path,
        D=D_eff,
        rho_eff=conf.rho_eff,
        a=conf.a,
        r1=conf.r1,
        b=conf.b,
    )
    print('\n=== Гомогенизированные параметры (вариант 3, Delaunay) ===')
    print(f'rho_eff = {conf.rho_eff:.6f}')
    print('C_eff (нотация Фойгта [xx, yy, xy]):')
    print(np.array2string(D_eff, precision=6, suppress_small=True))
    print(f'Проверка симметрии max|C - C^T| = {np.max(np.abs(D_eff - D_eff.T)):.2e}')
    print(f'Коэффициенты сохранены в: {npz_path}\n')
    yield None


# =============================================================================
# ЭТАП 3. ДЕКЛАРАТИВНОЕ ОПИСАНИЕ ЗАДАЧИ ГОМОГЕНИЗАЦИИ ДЛЯ SFEPY-RUN
# =============================================================================

def define(a=1.0, r1=0.35, b=0.32, h_cell=0.04, order=1, output_dir='output'):
    os.makedirs(output_dir, exist_ok=True)
    coors, conn, mat_id = _build_unit_cell_mesh(a, r1, b, h_cell)

    # Сохраняем картинку ячейки и VTK-файл сетки (вместо UserMeshIO для Windows)
    _plot_unit_cell(coors, conn, mat_id, a, r1, b,
                    os.path.join(output_dir, 'unit_cell_v3.png'))
    mesh_file = os.path.join(output_dir, 'unit_cell_v3.vtk')
    Mesh.from_data('unit_cell_v3', coors, None, [conn], [mat_id], ['2_3']).write(
        mesh_file, io='auto'
    )

    # Аналитический расчёт эффективной плотности (среднее по площади ячейки Рис. 3.2)
    area_tot = a**2
    area_3 = b**2
    area_2 = np.pi * r1**2 - area_3
    area_1 = area_tot - np.pi * r1**2
    rho_eff = float(
        MATERIALS[1]['rho'] * area_1
        + MATERIALS[2]['rho'] * area_2
        + MATERIALS[3]['rho'] * area_3
    ) / area_tot

    mat_D = {
        g: stiffness_from_lame(2, lam=MATERIALS[g]['lam'], mu=MATERIALS[g]['mu'])
        for g in (1, 2, 3)
    }

    eps = 1e-9 * a
    regions = {
        'Y': 'all',
        'Mat1': 'cells of group 1',
        'Mat2': 'cells of group 2',
        'Mat3': 'cells of group 3',
        'Corners': (
            f'vertices in ((x < {eps}) | (x > {a - eps}))'
            f' & ((y < {eps}) | (y > {a - eps}))',
            'vertex',
        ),
        'Left': (
            f'vertices in (x < {eps}) & (y > {eps}) & (y < {a - eps})',
            'vertex',
        ),
        'Right': (
            f'vertices in (x > {a - eps}) & (y > {eps}) & (y < {a - eps})',
            'vertex',
        ),
        'Bottom': (
            f'vertices in (y < {eps}) & (x > {eps}) & (x < {a - eps})',
            'vertex',
        ),
        'Top': (
            f'vertices in (y > {a - eps}) & (x > {eps}) & (x < {a - eps})',
            'vertex',
        ),
    }

    functions = {
        'match_x_line': (per.match_x_line,),
        'match_y_line': (per.match_y_line,),
    }

    materials = {
        'm1': ({'D': mat_D[1]},),
        'm2': ({'D': mat_D[2]},),
        'm3': ({'D': mat_D[3]},),
    }

    fields = {
        'corrector': ('real', 'vector', 'Y', order),
    }

    variables = {
        'u': ('unknown field', 'corrector'),
        'v': ('test field', 'corrector', 'u'),
        'Pi': ('parameter field', 'corrector', 'u'),
        'Pi1': ('parameter field', 'corrector', '(set-to-None)'),
        'Pi2': ('parameter field', 'corrector', '(set-to-None)'),
    }

    ebcs = {
        'fixed_u': ('Corners', {'u.all': 0.0}),
    }

    epbcs = {
        'periodic_x': (['Left', 'Right'], {'u.all': 'u.all'}, 'match_y_line'),
        'periodic_y': (['Bottom', 'Top'], {'u.all': 'u.all'}, 'match_x_line'),
    }

    integrals = {
        'i': 2 * order,
    }

    # --- Задачи корректоров (ShapeDimDim + CorrDimDim) ---
    requirements = {
        'pis': {
            'variables': ['u'],
            'class': cb.ShapeDimDim,
        },
        'corrs_rs': {
            'requires': ['pis'],
            'ebcs': ['fixed_u'],
            'epbcs': ['periodic_x', 'periodic_y'],
            'equations': {
                'balance_of_forces': """
                    dw_lin_elastic.i.Mat1(m1.D, v, u)
                  + dw_lin_elastic.i.Mat2(m2.D, v, u)
                  + dw_lin_elastic.i.Mat3(m3.D, v, u)
                  = - dw_lin_elastic.i.Mat1(m1.D, v, Pi)
                    - dw_lin_elastic.i.Mat2(m2.D, v, Pi)
                    - dw_lin_elastic.i.Mat3(m3.D, v, Pi)
                """,
            },
            'set_variables': [('Pi', 'pis', 'u')],
            'class': cb.CorrDimDim,
            'save_name': 'corrs_v3',
            'is_linear': True,
        },
    }

    # --- Вычисление эффективного тензора упругости C_eff (3x3) ---
    coefs = {
        'D': {
            'requires': ['pis', 'corrs_rs'],
            'expression': """
                dw_lin_elastic.i.Mat1(m1.D, Pi1, Pi2)
              + dw_lin_elastic.i.Mat2(m2.D, Pi1, Pi2)
              + dw_lin_elastic.i.Mat3(m3.D, Pi1, Pi2)
            """,
            'set_variables': [
                ('Pi1', ('pis', 'corrs_rs'), 'u'),
                ('Pi2', ('pis', 'corrs_rs'), 'u'),
            ],
            'class': cb.CoefSymSym,
        },
    }

    solvers = {
        'ls': ('ls.scipy_direct', {}),
        'newton': ('nls.newton', {
            'i_max': 1,
            'eps_a': 1e-10,
            'eps_r': 1e-10,
            'is_linear': True,
        }),
    }

    options = {
        'nls': 'newton',
        'ls': 'ls',
        'coefs': 'coefs',
        'requirements': 'requirements',
        'volume': {
            'variables': ['u'],
            'expression': 'ev_volume.i.Y(u)',
        },
        'output_dir': output_dir,
        'coefs_filename': 'v3_coefs',
        'parametric_hook': 'save_coefs_hook',
        'float_format': '%.12e',
    }

    return {
        'a': a,
        'r1': r1,
        'b': b,
        'rho_eff': rho_eff,
        'output_dir': output_dir,
        'filename_mesh': mesh_file,
        'regions': regions,
        'functions': functions,
        'materials': materials,
        'fields': fields,
        'variables': variables,
        'ebcs': ebcs,
        'epbcs': epbcs,
        'integrals': integrals,
        'requirements': requirements,
        'coefs': coefs,
        'solvers': solvers,
        'options': options,
        'save_coefs_hook': _save_coefs_hook,
    }
