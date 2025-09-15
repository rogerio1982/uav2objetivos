from users import Users
from uavs import Uavs
from calcchannel_atgg import calculate_channel
import random
import numpy as np
import math
import matplotlib.pyplot as plt
import os

# Configuração do problema
uav = 12  # número de UAVs a posicionar
s = 100  # número de usuários
resBlo = 100  # resource blocks
areax = 1000
areay = 1000
t = 40   # tempo de simulação (não utilizado diretamente aqui)
hmin = 30
hmax = 100

def make_users() -> list:

    np.random.seed(42)

    alluser = []
    for i in range(s):
        
        x = np.random.uniform(0, areax)
        y = np.random.uniform(0, areay)
        us = Users(i, x, y, 0, np.random.uniform(1e6, 5e6), 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0) 
        setattr(us, 'height', 1.6)
        setattr(us, 'RB_needed', 0)
        setattr(us, 'RB_allocated', 0)
        setattr(us, 'DR_served', 0.0)
        alluser.append(us)
    return alluser

def clone_uavs(uavs_list: list) -> list:
    cloned = []
    for u in uavs_list:
        c = Uavs(u.ID, u.X, u.Y, u.RP, u.Fr, u.B, u.U, u.VU, u.D, u.PRB, u.PRB_F, u.F, u.C, u.I, u.Cob, u.H, u.Int, u.UB, u.MAX_U)
        setattr(c, 'height', c.H)
        cloned.append(c)
    return cloned

def build_uav(ID: int, x: float, y: float, h: float) -> Uavs:
    h = max(hmin, min(hmax, float(h)))
    cob = h * 2  # raio de cobertura aproximado
    u = Uavs(ID, x, y, 23, 2.4, 10e6, 0, 0, True, resBlo, resBlo, False, "False", 0, cob, h, 0, 0, 0)
    setattr(u, 'height', u.H)
    return u

def evaluate_set(alluav: list, users: list) -> tuple:
    # Avalia conectando usuários ao melhor UAV disponível (greedy por usuário)
    sim_uavs = clone_uavs(alluav)
    on = 0
    total_throughput = 0.0
    for u in users:
        best = None
        best_ch = None
        best_tp = 0.0
        for s_uav in sim_uavs:
            ch = calculate_channel(u, s_uav, sim_uavs)
            if ch and ch[0] > 0:
                tp = float(ch[0])
                rb_needed = int(ch[5])
                if s_uav.PRB_F >= rb_needed and tp > best_tp:
                    best_tp = tp
                    best = s_uav
                    best_ch = ch
        if best is not None and best_ch is not None:
            best.PRB_F -= int(best_ch[5])
            on += 1
            total_throughput += float(best_ch[0])
    return on, total_throughput

def greedy_place(users: list, k: int):
    placed = []
    # estatísticas de evolução por passo (após cada UAV colocado)
    gen_list = []
    thr_list = []
    users_list = []
    # grade de candidatos
    steps = 6
    xs = np.linspace(0, areax, steps)
    ys = np.linspace(0, areay, steps)
    hs = np.linspace(hmin, hmax, 4)
    for idx in range(k):
        best_gain = (-1, -1.0)
        best_uav = None
        for x in xs:
            for y in ys:
                for h in hs:
                    cand = build_uav(idx, float(x), float(y), float(h))
                    current = placed + [cand]
                    on, tp = evaluate_set(current, users)
                    # ordena por (usuarios, throughput)
                    gain = (on, tp)
                    if gain > best_gain:
                        best_gain = gain
                        best_uav = cand
        placed.append(best_uav)
        gen_list.append(idx + 1)
        users_list.append(best_gain[0])
        thr_list.append(best_gain[1] / 1e6)
        print(f"Greedy: adicionado UAV {idx} em ({best_uav.X:.1f}, {best_uav.Y:.1f}, h={best_uav.H:.1f}) -> usuários={best_gain[0]}, throughput={best_gain[1]/1e6:.2f} Mbps")
    return placed, gen_list, thr_list, users_list

def plot_results(alluav: list, users: list, gen_list=None, thr_list=None, users_list=None):
    out_dir = 'image_greedy'
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    # Gráfico 1: Evolução do Throughput
    if gen_list is not None and thr_list is not None:
        plt.figure(figsize=(8, 6))
        plt.plot(gen_list, thr_list)
        plt.title("Evolução do Throughput Médio (Greedy)")
        plt.xlabel("Passo (UAVs posicionados)")
        plt.ylabel("Throughput (Mbps)")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, '1-throughput_evolution.png'), dpi=300, bbox_inches='tight')
        plt.close()

    # Gráfico 2: Evolução de Usuários Conectados
    if gen_list is not None and users_list is not None:
        plt.figure(figsize=(8, 6))
        plt.plot(gen_list, users_list)
        plt.title("Evolução de Usuários Conectados (Greedy)")
        plt.xlabel("Passo (UAVs posicionados)")
        plt.ylabel("Número de Usuários")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, '2-users_evolution.png'), dpi=300, bbox_inches='tight')
        plt.close()

    # 2D snapshot
    plt.figure(figsize=(8, 6))
    user_x = [u.X for u in users]
    user_y = [u.Y for u in users]
    plt.scatter(user_x, user_y, c='blue', label='Usuários', alpha=0.6)
    for i, s_uav in enumerate(alluav):
        circle = plt.Circle((s_uav.X, s_uav.Y), s_uav.Cob, color='red', fill=False, linestyle='--', alpha=0.3)
        plt.gca().add_patch(circle)
        plt.scatter(s_uav.X, s_uav.Y, c='red', marker='^', s=100, label=f'UAV {i+1} (h={s_uav.H:.1f}m)')
    plt.title("Greedy - Posição 2D dos Usuários e UAVs")
    plt.xlabel("Posição X (m)")
    plt.ylabel("Posição Y (m)")
    plt.grid(True)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xlim(0, areax)
    plt.ylim(0, areay)
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '4-2d_positions.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 3D visualization
    try:
        ax = plt.subplot(111, projection='3d')
        user_x = [u.X for u in users]
        user_y = [u.Y for u in users]
        user_z = [0] * len(users)
        ax.scatter(user_x, user_y, user_z, c='blue', label='Usuários', alpha=0.6)
        for i, s_uav in enumerate(alluav):
            ax.scatter(s_uav.X, s_uav.Y, s_uav.H, c='red', marker='^', s=100, label=f'UAV {i+1} (h={s_uav.H:.1f}m)')
        ax.set_title("Greedy - Visualização 3D dos UAVs e Usuários")
        ax.set_xlabel("Posição X (m)")
        ax.set_ylabel("Posição Y (m)")
        ax.set_zlabel("Altura (m)")
        ax.grid(True)
        ax.legend(bbox_to_anchor=(1.15, 1), loc='upper left')
        ax.set_xlim(0, areax)
        ax.set_ylim(0, areay)
        max_h = max([s.H for s in alluav]) if alluav else hmax
        ax.set_zlim(0, max_h * 1.2)
        ax.view_init(elev=20, azim=45)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, '5-3d_visualization.png'), dpi=300, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"Erro ao gerar gráfico 3D (Greedy): {str(e)}")
        
def main():
    print("Executando abordagem Greedy para posicionamento de UAVs...")
    users = make_users()
    alluav, gen_list, thr_list, users_list = greedy_place(users, uav)

    on, tp = evaluate_set(alluav, users)
    print(f"Usuários conectados: {on} de {len(users)}")
    print(f"Throughput total: {tp/1e6:.2f} Mbps")

    # Imprimir métricas detalhadas dos usuários conectados
    sim_uavs = clone_uavs(alluav)
    for u in users:
        best = None
        best_ch = None
        best_tp = 0.0
        for s_uav in sim_uavs:
            ch = calculate_channel(u, s_uav, sim_uavs)
            if ch and ch[0] > 0:
                tp_u = float(ch[0])
                rb_needed = int(ch[5])
                if s_uav.PRB_F >= rb_needed and tp_u > best_tp:
                    best_tp = tp_u
                    best = s_uav
                    best_ch = ch
        if best and best_ch:
            rb_needed = int(best_ch[5])
            # DR_served proporcional aos RBs alocados e limitado pela demanda do usuário
            dr_served = min(u.R_DR, rb_needed * (best_ch[0] / best.PRB))
            print(
                f"User {u.ID}: Troughput={best_ch[0]/1e6:.2f} Mbps, "
                f"CQI={best_ch[1]}, SINR={best_ch[2]:.2f} dB, PRX={best_ch[3]} dBm, "
                f"R_DR = {u.R_DR/1e6:.2f} Mbps, RB_needed={rb_needed}, RB_alloc={rb_needed}, "
                f"DR_served={dr_served/1e6:.2f} Mbps"
            )
            best.PRB_F -= rb_needed

    plot_results(alluav, users, gen_list, thr_list, users_list)

if __name__ == "__main__":
    main()
