"""
Декларативный файл конфигурации SfePy: ЭТАПЫ 1, 2, 3 (макро) и 4 (вариант 3).
Согласованная треугольная сетка Delaunay с гладкими окружностями включений (r1)
и центральной круглой полости S5 (cavity_r).

Решает гармоническое уравнение Ламе на пластине из N1 x N2 ячеек (Рис. 3.2):
    (lam + mu) grad(div u) + mu Lap(u) + rho * omega^2 * u = 0
    на S1 (x = 0): постоянная нормальная нагрузка tau_n = 1;
    на S2, S3, S4 (и S5 при наличии полости): свободные границы (tau_n = 0).

Примеры запуска через sfepy-run:
  1) Рис. 0 (без полости), композит:
       sfepy-run v3_plate.py -d "omega=0.4"
  2) Рис. 0 (без полости), эффективная среда (сначала запустить v3_homogen.py):
       sfepy-run v3_plate.py -d "omega=0.4,homogenized=True"
  3) Рис. 3.1 (с круглой полостью S5), композит:
       sfepy-run v3_plate.py -d "omega=0.4,with_cavity=True"
  4) Рис. 3.1 (с круглой полостью S5), эффективная среда:
       sfepy-run v3_plate.py -d "omega=0.4,with_cavity=True,homogenized=True"
  5) Свои размеры ячейки, пластины и радиус полости:
       sfepy-run v3_plate.py -d "n1=8,n2=4,omega=0.8,with_cavity=True,cavity_r=0.85"

Когда в папке output/ есть оба расчёта (композит и гомогенизация) для одних
и тех же параметров, post_process автоматически печатает ошибки L2 / L_inf
и сохраняет сравнительный график compare_*.png.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.tri import Triangulation
from scipy.spatial import Delaunay

from sfepy.base.base import Struct
from sfepy.discrete.fem import Mesh
from sfepy.discrete.fem.meshio import UserMeshIO
from sfepy.mechanics.matcoefs import stiffness_from_lame


# =============================================================================
# ПАРАМЕТРЫ МАТЕРИАЛОВ (должны совпадать с v3_homogen.py)
# =============================================================================
MATERIALS = {
    1: {'lam': 2.0,  'mu': 1.0, 'rho': 1.0},   # внешняя матрица (синий)
    2: {'lam': 6.0,  'mu': 3.0, 'rho': 2.0},   # круг радиуса r1 (розовый)
    3: {'lam': 12.0, 'mu': 6.0, 'rho': 3.5},   # квадрат b x b (зелёный)
}


# =============================================================================
# ЭТАП 1. ПАРАМЕТРИЧЕСКАЯ ГЕОМЕТРИЯ И СЕТКА DELAUNAY ПЛАСТИНЫ (РИС. 0 / 3.1)
# =============================================================================

def _validate_plate_geometry(n1, n2, a, r1, b, with_cavity, cavity_r):
    """Проверяет корректность параметров ячейки и круглой полости S5."""
    if n1 < 1 or n2 < 1 or a <= 0.0:
        raise ValueError('Требуется n1 >= 1, n2 >= 1 и a > 0.')
    if not (0.0 < r1 < 0.5 * a):
        raise ValueError(f'Требуется 0 < r1 < a / 2, получено r1={r1}, a={a}.')
    if not (0.0 < b < r1 * np.sqrt(2.0)):
        raise ValueError(
            f'Квадрат b x b должен строго помещаться внутри круга r1 '
            f'(0 < b < {r1 * np.sqrt(2.0):.4g}), получено b={b}.'
        )
    lx, ly = n1 * a, n2 * a
    if with_cavity and not (0.0 < cavity_r < 0.5 * min(lx, ly)):
        raise ValueError(
            f'Круглая полость S5 должна строго помещаться внутри пластины '
            f'(0 < cavity_r < {0.5 * min(lx, ly):.4g}), получено cavity_r={cavity_r}.'
        )


def _classify_cell(x_loc, y_loc, a, r1, b):
    """Классификация материалов (1, 2, 3) в локальных координатах ячейки [0, a]^2."""
    cx = cy = 0.5 * a
    mat_id = np.ones_like(x_loc, dtype=np.int32)

    in_circle = np.hypot(x_loc - cx, y_loc - cy) <= r1
    mat_id[in_circle] = 2

    in_square = (np.abs(x_loc - cx) <= 0.5 * b) & (np.abs(y_loc - cy) <= 0.5 * b)
    mat_id[in_square] = 3
    return mat_id


def _dist_to_square_boundary(pts, cx, cy, b):
    """Точное евклидово расстояние от точек pts до контура квадрата b x b."""
    dx = np.abs(pts[:, 0] - cx) - 0.5 * b
    dy = np.abs(pts[:, 1] - cy) - 0.5 * b
    outside = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
    inside = np.minimum(np.maximum(dx, dy), 0.0)
    return np.abs(outside + inside)


def _build_plate_mesh(n1, n2, a, r1, b, h_mesh, with_cavity, cavity_r):
    """
    Строит согласованную треугольную сетку Delaunay для пластины [0, N1*a] x [0, N2*a]:
      - узлы точно на внешнем контуре S1..S4,
      - узлы точно на окружностях r1 и квадратах b x b в каждой из N1 x N2 ячеек,
      - при with_cavity=True: кольцо узлов на круглой полости S5 (Рис. 3.1) с удалением
        внутренних треугольников и переиндексацией вершин.
    """
    _validate_plate_geometry(n1, n2, a, r1, b, with_cavity, cavity_r)
    lx, ly = n1 * a, n2 * a
    cx_cav, cy_cav = 0.5 * lx, 0.5 * ly

    # 1. Внешний контур прямоугольной пластины S1..S4
    nx_ext = max(4, int(np.ceil(lx / h_mesh)))
    ny_ext = max(4, int(np.ceil(ly / h_mesh)))
    tx = np.linspace(0.0, lx, nx_ext + 1)
    ty = np.linspace(0.0, ly, ny_ext + 1)
    outer = np.vstack([
        np.c_[tx, np.zeros_like(tx)],
        np.c_[np.full_like(ty[1:], lx), ty[1:]],
        np.c_[tx[-2::-1], np.full(nx_ext, ly)],
        np.c_[np.zeros(ny_ext - 1), ty[-2:0:-1]],
    ])

    # 2. Контуры включений (круг r1 и квадрат b x b) в каждой ячейке
    n_sq = max(2, int(np.ceil(b / h_mesh)))
    t_sq = np.linspace(-0.5 * b, 0.5 * b, n_sq + 1)
    sq_tpl = np.vstack([
        np.c_[t_sq, np.full_like(t_sq, -0.5 * b)],
        np.c_[np.full_like(t_sq[1:], 0.5 * b), t_sq[1:]],
        np.c_[t_sq[-2::-1], np.full(n_sq, 0.5 * b)],
        np.c_[np.full(n_sq - 1, -0.5 * b), t_sq[-2:0:-1]],
    ])

    n_circ = 4 * max(4, int(np.ceil(2.0 * np.pi * r1 / (4.0 * h_mesh))))
    phi = 2.0 * np.pi * np.arange(n_circ) / n_circ
    circ_tpl = np.c_[r1 * np.cos(phi), r1 * np.sin(phi)]
    cell_tpl = np.vstack([sq_tpl, circ_tpl])

    feat_chunks = []
    for i in range(n1):
        for j in range(n2):
            shift = np.array([(i + 0.5) * a, (j + 0.5) * a])
            feat_chunks.append(cell_tpl + shift)
    features = np.vstack(feat_chunks)

    # 3. Кольцо узлов круглой полости S5 (при with_cavity=True)
    min_d_cav = 0.65 * h_mesh
    if with_cavity:
        n_cav = 4 * max(6, int(np.ceil(2.0 * np.pi * cavity_r / (4.0 * h_mesh))))
        phi_c = 2.0 * np.pi * np.arange(n_cav) / n_cav
        cavity_ring = np.c_[
            cx_cav + cavity_r * np.cos(phi_c),
            cy_cav + cavity_r * np.sin(phi_c),
        ]
        # Убираем точки включений, попавшие внутрь полости или слишком близко к ней
        d_feat_cav = np.hypot(features[:, 0] - cx_cav, features[:, 1] - cy_cav)
        features = features[d_feat_cav > cavity_r + min_d_cav]
    else:
        cavity_ring = np.empty((0, 2))

    # 4. Внутренние узлы на треугольной решётке по всей пластине
    nx_bg = max(4, round(lx / h_mesh))
    ny_bg = max(4, round(ly / (h_mesh * np.sqrt(3.0) / 2.0)))
    hx, hy = lx / nx_bg, ly / ny_bg
    rows = []
    for j in range(1, ny_bg):
        if j % 2 == 0:
            x = np.linspace(0.0, lx, nx_bg + 1)[1:-1]
        else:
            x = (np.arange(nx_bg) + 0.5) * hx
        rows.append(np.c_[x, np.full_like(x, j * hy)])
    pts = np.vstack(rows) if rows else np.empty((0, 2))

    # Фильтруем фоновые узлы, близкие к внешним границам, включениям или полости S5
    min_d_ext = 0.55 * h_mesh
    min_d_int = 0.65 * h_mesh
    d_ext = np.minimum.reduce([pts[:, 0], lx - pts[:, 0], pts[:, 1], ly - pts[:, 1]])
    x_loc = np.mod(pts[:, 0], a)
    y_loc = np.mod(pts[:, 1], a)
    d_circ = np.abs(np.hypot(x_loc - 0.5 * a, y_loc - 0.5 * a) - r1)
    d_sq = _dist_to_square_boundary(np.c_[x_loc, y_loc], 0.5 * a, 0.5 * a, b)

    keep = (d_ext > min_d_ext) & (d_circ > min_d_int) & (d_sq > min_d_int)
    if with_cavity:
        d_cav = np.hypot(pts[:, 0] - cx_cav, pts[:, 1] - cy_cav)
        keep &= (d_cav > cavity_r + min_d_cav)
    pts = pts[keep]

    coors = np.vstack([outer, cavity_ring, features, pts])
    conn = Delaunay(coors).simplices.astype(np.int32)

    # Принудительная положительная ориентация вершин треугольников
    p = coors[conn]
    det = ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
           - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    conn[det < 0.0] = conn[det < 0.0][:, [0, 2, 1]]

    centers = coors[conn].mean(axis=1)

    # Вырезаем элементы внутри круглой полости S5 и удаляем неиспользуемые узлы
    if with_cavity:
        in_cav = np.hypot(centers[:, 0] - cx_cav, centers[:, 1] - cy_cav) < cavity_r
        conn = conn[~in_cav]
        centers = centers[~in_cav]
        used_nodes, inv = np.unique(conn, return_inverse=True)
        coors = coors[used_nodes]
        conn = inv.reshape((-1, 3)).astype(np.int32)

    mat_id = _classify_cell(np.mod(centers[:, 0], a), np.mod(centers[:, 1], a),
                            a, r1, b)
    return coors, conn, mat_id


# =============================================================================
# ЭТАП 4. ФУНКЦИИ ВИЗУАЛИЗАЦИИ И СРАВНЕНИЯ РЕЗУЛЬТАТОВ
# =============================================================================

def _compute_errors(coors, conn, u_comp, u_hom):
    """Относительные погрешности L2 и L_inf между композитом и гомогенизацией."""
    pts = coors[conn]
    areas = 0.5 * np.abs(
        (pts[:, 1, 0] - pts[:, 0, 0]) * (pts[:, 2, 1] - pts[:, 0, 1])
        - (pts[:, 2, 0] - pts[:, 0, 0]) * (pts[:, 1, 1] - pts[:, 0, 1])
    )
    diff_sq = np.sum((u_comp - u_hom)**2, axis=1)
    ref_sq = np.sum(u_comp**2, axis=1)

    l2_diff = np.sqrt(np.sum(diff_sq[conn].mean(axis=1) * areas))
    l2_ref = np.sqrt(np.sum(ref_sq[conn].mean(axis=1) * areas))
    rel_l2 = 100.0 * l2_diff / max(l2_ref, 1e-15)
    rel_linf = 100.0 * np.sqrt(diff_sq.max()) / max(np.sqrt(ref_sq.max()), 1e-15)
    return rel_l2, rel_linf


def _plot_comparison(coors, conn, u_comp, u_hom, omega, case_label, rel_l2, fname):
    """Строит 4-панельный график сравнения композита и эффективной среды."""
    tri = Triangulation(coors[:, 0], coors[:, 1], conn)
    mag_c = np.linalg.norm(u_comp, axis=1)
    mag_h = np.linalg.norm(u_hom, axis=1)
    mag_d = np.linalg.norm(u_comp - u_hom, axis=1)
    vmax = max(mag_c.max(), mag_h.max(), 1e-12)

    fig, axs = plt.subplots(2, 2, figsize=(13, 7.5), layout='constrained')
    im0 = axs[0, 0].tripcolor(tri, mag_c, shading='gouraud', cmap='viridis', vmin=0, vmax=vmax)
    axs[0, 0].set_aspect('equal')
    axs[0, 0].set_title(f'Композит: |u| ({case_label}, ω = {omega:g})')
    fig.colorbar(im0, ax=axs[0, 0], shrink=0.85)

    im1 = axs[0, 1].tripcolor(tri, mag_h, shading='gouraud', cmap='viridis', vmin=0, vmax=vmax)
    axs[0, 1].set_aspect('equal')
    axs[0, 1].set_title(f'Гомогенизация: |u| ({case_label}, ω = {omega:g})')
    fig.colorbar(im1, ax=axs[0, 1], shrink=0.85)

    im2 = axs[1, 0].tripcolor(tri, mag_d, shading='gouraud', cmap='magma')
    axs[1, 0].set_aspect('equal')
    axs[1, 0].set_title(f'Разность |u_comp - u_hom| (L2 ошибка: {rel_l2:.2f}%)')
    fig.colorbar(im2, ax=axs[1, 0], shrink=0.85)

    lx = coors[:, 0].max()
    mask_s3 = np.abs(coors[:, 0] - lx) < 1e-8 * max(lx, 1.0)
    idx = np.argsort(coors[mask_s3, 1])
    y_s3 = coors[mask_s3, 1][idx]
    axs[1, 1].plot(y_s3, mag_c[mask_s3][idx], 'b-', lw=2.0, label='Композит')
    axs[1, 1].plot(y_s3, mag_h[mask_s3][idx], 'r--', lw=2.0, label='Гомогенизация')
    axs[1, 1].set_xlabel('y вдоль правой границы S3')
    axs[1, 1].set_ylabel('|u|')
    axs[1, 1].set_title('Профиль |u| на свободной границе S3')
    axs[1, 1].grid(True, alpha=0.35)
    axs[1, 1].legend()

    fig.savefig(fname, dpi=140)
    plt.close(fig)


# =============================================================================
# ЭТАПЫ 2 И 3 (МАКРО). ДЕКЛАРАТИВНОЕ ОПИСАНИЕ ЗАДАЧИ ДЛЯ SFEPY-RUN
# =============================================================================

def define(n1=6, n2=3, a=1.0, r1=0.35, b=0.32,
           omega=0.4, tau_n=1.0, with_cavity=False, cavity_r=0.75,
           homogenized=False, h_mesh=0.08, order=1,
           output_dir='output', coefs_file='output/v3_homog_coefs.npz'):
    os.makedirs(output_dir, exist_ok=True)

    # --- Построение сетки Delaunay (Этап 1) ---
    coors, conn, mat_id = _build_plate_mesh(
        n1, n2, a, r1, b, h_mesh, with_cavity, cavity_r
    )

    geom_tag = 'fig3_1' if with_cavity else 'fig0'
    geom_label = 'Рис. 3.1 (круглая полость S5)' if with_cavity else 'Рис. 0 (без полости)'
    mode_tag = 'hom' if homogenized else 'comp'
    run_id = f'{geom_tag}_n{n1}x{n2}_w{omega:g}'
    mesh_name = f'plate_v3_{run_id}_{mode_tag}'

    # Сохраняем схему разбиения пластины на материалы
    mesh_png = os.path.join(output_dir, f'mesh_v3_{geom_tag}_n{n1}x{n2}.png')
    if not os.path.exists(mesh_png):
        cmap = ListedColormap(['#6f8ec9', '#d81b7a', '#0f9d58'])
        fig, ax = plt.subplots(figsize=(9.0, 4.5), layout='constrained')
        ax.tripcolor(coors[:, 0], coors[:, 1], conn, facecolors=mat_id,
                     cmap=cmap, vmin=1, vmax=3, edgecolors='#333333', linewidth=0.15)
        ax.set_aspect('equal')
        ax.set_xlim(0.0, n1 * a)
        ax.set_ylim(0.0, n2 * a)
        ax.set_title(f'{geom_label} (Delaunay): {n1}x{n2} ячеек ({len(conn)} треуг.)')
        fig.savefig(mesh_png, dpi=150)
        plt.close(fig)

    # --- Хук передачи сетки в SfePy ---
    def mesh_hook(mesh, mode):
        if mode == 'read':
            return Mesh.from_data(mesh_name, coors, None, [conn], [mat_id], ['2_3'])
        elif mode == 'write':
            pass

    # --- Постобработка (Этап 4): сохранение |u|, .npz и автосравнение ---
    def post_process(out, pb, state, extend=False):
        u_nodal = out['u'].data.reshape((coors.shape[0], 2))
        u_mag = np.linalg.norm(u_nodal, axis=1)

        # Добавляем скалярное поле |u| в выходной VTK-файл для ParaView / sfepy-view
        out['u_mag'] = Struct(name='output_data', mode='vertex',
                              data=u_mag[:, None, None, None], dofs=None)

        # Сохраняем текущее решение для последующего сравнения
        cur_npz = os.path.join(output_dir, f'sol_v3_{run_id}_{mode_tag}.npz')
        np.savez(cur_npz, u=u_nodal, coors=coors, conn=conn)

        # Если уже посчитан парный вариант (композит <-> гомогенизация), сравниваем
        comp_npz = os.path.join(output_dir, f'sol_v3_{run_id}_comp.npz')
        hom_npz = os.path.join(output_dir, f'sol_v3_{run_id}_hom.npz')
        if os.path.exists(comp_npz) and os.path.exists(hom_npz):
            u_c = np.load(comp_npz)['u']
            u_h = np.load(hom_npz)['u']
            if u_c.shape == u_h.shape:
                rel_l2, rel_linf = _compute_errors(coors, conn, u_c, u_h)
                cmp_png = os.path.join(output_dir, f'compare_v3_{run_id}.png')
                _plot_comparison(coors, conn, u_c, u_h, omega, geom_label,
                                 rel_l2, cmp_png)
                print(f'\n=== СРАВНЕНИЕ ВАРИАНТА 3 ({geom_label}, N={n1}x{n2}, ω={omega:g}) ===')
                print(f'Отн. погрешность L2    = {rel_l2:.2f}%')
                print(f'Отн. погрешность L_inf = {rel_linf:.2f}%')
                print(f'График сохранён в: {cmp_png}\n')

        return out

    filename_mesh = UserMeshIO(mesh_hook)

    # --- Области и граница нагрузки S1 ---
    # Свободные границы S2, S3, S4 (и S5 при наличии полости) свободны автоматически.
    eps = 1e-9 * max(n1 * a, 1.0)
    regions = {
        'Omega': 'all',
        'Mat1': 'cells of group 1',
        'Mat2': 'cells of group 2',
        'Mat3': 'cells of group 3',
        'S1': (f'vertices in (x < {eps})', 'facet'),
    }

    fields = {
        'displacement': ('real', 'vector', 'Omega', order),
    }

    variables = {
        'u': ('unknown field', 'displacement', 0),
        'v': ('test field', 'displacement', 'u'),
    }

    # Обязательный ключ для валидатора sfepy-run (закреплений нет, все границы свободные)
    ebcs = {}

    integrals = {
        'i': 2 * order,
    }

    # Скалярная нормальная нагрузка tau_n = 1 на левой границе S1
    load_val = float(tau_n)

    # --- Выбор физики: композит (Этап 2) или эффективная среда (Этап 3) ---
    if not homogenized:
        materials = {
            'm1': ({'D': stiffness_from_lame(2, lam=MATERIALS[1]['lam'], mu=MATERIALS[1]['mu']),
                    'rho_w2': float(MATERIALS[1]['rho']) * omega**2},),
            'm2': ({'D': stiffness_from_lame(2, lam=MATERIALS[2]['lam'], mu=MATERIALS[2]['mu']),
                    'rho_w2': float(MATERIALS[2]['rho']) * omega**2},),
            'm3': ({'D': stiffness_from_lame(2, lam=MATERIALS[3]['lam'], mu=MATERIALS[3]['mu']),
                    'rho_w2': float(MATERIALS[3]['rho']) * omega**2},),
            'load': ({'val': load_val},),
        }
        equations = {
            'lame_composite': """
                dw_lin_elastic.i.Mat1(m1.D, v, u)
              + dw_lin_elastic.i.Mat2(m2.D, v, u)
              + dw_lin_elastic.i.Mat3(m3.D, v, u)
              - dw_dot.i.Mat1(m1.rho_w2, v, u)
              - dw_dot.i.Mat2(m2.rho_w2, v, u)
              - dw_dot.i.Mat3(m3.rho_w2, v, u)
              = dw_surface_ltr.i.S1(load.val, v)
            """,
        }
    else:
        if not os.path.exists(coefs_file):
            raise FileNotFoundError(
                f'Файл {coefs_file} не найден. Сначала выполните гомогенизацию:\n'
                f'    sfepy-run --app=homogen v3_homogen.py'
            )
        hdata = np.load(coefs_file)
        materials = {
            'm_eff': ({'D': hdata['D'],
                       'rho_w2': float(hdata['rho_eff']) * omega**2},),
            'load': ({'val': load_val},),
        }
        equations = {
            'lame_homogenized': """
                dw_lin_elastic.i.Omega(m_eff.D, v, u)
              - dw_dot.i.Omega(m_eff.rho_w2, v, u)
              = dw_surface_ltr.i.S1(load.val, v)
            """,
        }

    # --- Линейный решатель для стационарной гармонической задачи ---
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
        'output_dir': output_dir,
        'post_process_hook': 'post_process',
    }

    return locals()
