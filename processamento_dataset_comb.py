import simulacaoDM as DM


# Variáveis globais para controle de qualquer modo
# Ponto de retomada manual
inicio_modo = 5
inicio_passo = 1.00
inicio_passo_adj = 1.00

# Flags de retomada
flag_modo = False
flag_passo = False
flag_passo_adj = False

# Z4
for i in range(11):
    modo = 5 + i
    
    if not flag_modo:
        if modo < inicio_modo: continue 
        flag_modo = True
    
    for j in range(41):
        passo = round(1.00 - (j*0.05), 2)
        if not flag_passo:
            if passo > inicio_passo: continue
            flag_passo = True
        
        for k in range(41):
            passo_adj = round(1.00 - (k * 0.05), 2)
            
            if not flag_passo_adj:
                if passo_adj > inicio_passo_adj: continue
                flag_passo_adj = True
            
            if passo != 0.00 and passo_adj != 0.00:
                CAMINHO = (
                    f"datasetDM/comb/Z4/"
                    f"Z4_Z{modo}_amp{passo:.2f}_AMP{passo_adj:.2f}.csv"
                )
                DM.guardar_imagens_comb(CAMINHO, 4, modo, passo, passo_adj)
                
# Z5
for i in range(10):
    modo = 6 + i
    
    if not flag_modo:
        if modo < inicio_modo: continue 
        flag_modo = True
    
    for j in range(41):
        passo = round(1.00 - (j*0.05), 2)
        if not flag_passo:
            if passo > inicio_passo: continue
            flag_passo = True
        
        for k in range(41):
            passo_adj = round(1.00 - (k * 0.05), 2)
            
            if not flag_passo_adj:
                if passo_adj > inicio_passo_adj: continue
                flag_passo_adj = True
            
            if passo != 0.00 and passo_adj != 0.00:
                CAMINHO = (
                    f"datasetDM/comb/Z5/"
                    f"Z5_Z{modo}_amp{passo:.2f}_AMP{passo_adj:.2f}.csv"
                )
                DM.guardar_imagens_comb(CAMINHO, 5, modo, passo, passo_adj)
                
# Z6
for i in range(9):
    modo = 7 + i
    
    if not flag_modo:
        if modo < inicio_modo: continue 
        flag_modo = True
    
    for j in range(41):
        passo = round(1.00 - (j*0.05), 2)
        if not flag_passo:
            if passo > inicio_passo: continue
            flag_passo = True
        
        for k in range(41):
            passo_adj = round(1.00 - (k * 0.05), 2)
            
            if not flag_passo_adj:
                if passo_adj > inicio_passo_adj: continue
                flag_passo_adj = True
            
            if passo != 0.00 and passo_adj != 0.00:
                CAMINHO = (
                    f"datasetDM/comb/Z6/"
                    f"Z6_Z{modo}_amp{passo:.2f}_AMP{passo_adj:.2f}.csv"
                )
                DM.guardar_imagens_comb(CAMINHO, 6, modo, passo, passo_adj)

# Z7
for i in range(8):
    modo = 8 + i
    
    if not flag_modo:
        if modo < inicio_modo: continue 
        flag_modo = True
    
    for j in range(41):
        passo = round(1.00 - (j*0.05), 2)
        if not flag_passo:
            if passo > inicio_passo: continue
            flag_passo = True
        
        for k in range(41):
            passo_adj = round(1.00 - (k * 0.05), 2)
            
            if not flag_passo_adj:
                if passo_adj > inicio_passo_adj: continue
                flag_passo_adj = True
            
            if passo != 0.00 and passo_adj != 0.00:
                CAMINHO = (
                    f"datasetDM/comb/Z7/"
                    f"Z7_Z{modo}_amp{passo:.2f}_AMP{passo_adj:.2f}.csv"
                )
                DM.guardar_imagens_comb(CAMINHO, 7, modo, passo, passo_adj)

# Z8
for i in range(7):
    modo = 9 + i
    
    if not flag_modo:
        if modo < inicio_modo: continue 
        flag_modo = True
    
    for j in range(41):
        passo = round(1.00 - (j*0.05), 2)
        if not flag_passo:
            if passo > inicio_passo: continue
            flag_passo = True
        
        for k in range(41):
            passo_adj = round(1.00 - (k * 0.05), 2)
            
            if not flag_passo_adj:
                if passo_adj > inicio_passo_adj: continue
                flag_passo_adj = True
            
            if passo != 0.00 and passo_adj != 0.00:
                CAMINHO = (
                    f"datasetDM/comb/Z8/"
                    f"Z8_Z{modo}_amp{passo:.2f}_AMP{passo_adj:.2f}.csv"
                )
                DM.guardar_imagens_comb(CAMINHO, 8, modo, passo, passo_adj)
                
# Z9
for i in range(6):
    modo = 10 + i
    
    if not flag_modo:
        if modo < inicio_modo: continue 
        flag_modo = True
    
    for j in range(41):
        passo = round(1.00 - (j*0.05), 2)
        if not flag_passo:
            if passo > inicio_passo: continue
            flag_passo = True
        
        for k in range(41):
            passo_adj = round(1.00 - (k * 0.05), 2)
            
            if not flag_passo_adj:
                if passo_adj > inicio_passo_adj: continue
                flag_passo_adj = True
            
            if passo != 0.00 and passo_adj != 0.00:
                CAMINHO = (
                    f"datasetDM/comb/Z9/"
                    f"Z9_Z{modo}_amp{passo:.2f}_AMP{passo_adj:.2f}.csv"
                )
                DM.guardar_imagens_comb(CAMINHO, 9, modo, passo, passo_adj)

# Z10
for i in range(5):
    modo = 11 + i
    
    if not flag_modo:
        if modo < inicio_modo: continue 
        flag_modo = True
    
    for j in range(41):
        passo = round(1.00 - (j*0.05), 2)
        if not flag_passo:
            if passo > inicio_passo: continue
            flag_passo = True
        
        for k in range(41):
            passo_adj = round(1.00 - (k * 0.05), 2)
            
            if not flag_passo_adj:
                if passo_adj > inicio_passo_adj: continue
                flag_passo_adj = True
            
            if passo != 0.00 and passo_adj != 0.00:
                CAMINHO = (
                    f"datasetDM/comb/Z10/"
                    f"Z10_Z{modo}_amp{passo:.2f}_AMP{passo_adj:.2f}.csv"
                )
                DM.guardar_imagens_comb(CAMINHO, 10, modo, passo, passo_adj)
                
# Z11
for i in range(4):
    modo = 12 + i
    
    if not flag_modo:
        if modo < inicio_modo: continue 
        flag_modo = True
    
    for j in range(41):
        passo = round(1.00 - (j*0.05), 2)
        if not flag_passo:
            if passo > inicio_passo: continue
            flag_passo = True
        
        for k in range(41):
            passo_adj = round(1.00 - (k * 0.05), 2)
            
            if not flag_passo_adj:
                if passo_adj > inicio_passo_adj: continue
                flag_passo_adj = True
            
            if passo != 0.00 and passo_adj != 0.00:
                CAMINHO = (
                    f"datasetDM/comb/Z11/"
                    f"Z11_Z{modo}_amp{passo:.2f}_AMP{passo_adj:.2f}.csv"
                )
                DM.guardar_imagens_comb(CAMINHO, 11, modo, passo, passo_adj)
                
# Z12
for i in range(3):
    modo = 13 + i
    
    if not flag_modo:
        if modo < inicio_modo: continue 
        flag_modo = True
    
    for j in range(41):
        passo = round(1.00 - (j*0.05), 2)
        if not flag_passo:
            if passo > inicio_passo: continue
            flag_passo = True
        
        for k in range(41):
            passo_adj = round(1.00 - (k * 0.05), 2)
            
            if not flag_passo_adj:
                if passo_adj > inicio_passo_adj: continue
                flag_passo_adj = True
            
            if passo != 0.00 and passo_adj != 0.00:
                CAMINHO = (
                    f"datasetDM/comb/Z12/"
                    f"Z12_Z{modo}_amp{passo:.2f}_AMP{passo_adj:.2f}.csv"
                )
                DM.guardar_imagens_comb(CAMINHO, 12, modo, passo, passo_adj)

# Z13
for i in range(2):
    modo = 14 + i
    
    if not flag_modo:
        if modo < inicio_modo: continue 
        flag_modo = True
    
    for j in range(41):
        passo = round(1.00 - (j*0.05), 2)
        if not flag_passo:
            if passo > inicio_passo: continue
            flag_passo = True
        
        for k in range(41):
            passo_adj = round(1.00 - (k * 0.05), 2)
            
            if not flag_passo_adj:
                if passo_adj > inicio_passo_adj: continue
                flag_passo_adj = True
            
            if passo != 0.00 and passo_adj != 0.00:
                CAMINHO = (
                    f"datasetDM/comb/Z13/"
                    f"Z13_Z{modo}_amp{passo:.2f}_AMP{passo_adj:.2f}.csv"
                )
                DM.guardar_imagens_comb(CAMINHO, 13, modo, passo, passo_adj)

# Z14
for i in range(1):
    modo = 15
    
    if not flag_modo:
        if modo < inicio_modo: continue 
        flag_modo = True
    
    for j in range(41):
        passo = round(1.00 - (j*0.05), 2)
        if not flag_passo:
            if passo > inicio_passo: continue
            flag_passo = True
        
        for k in range(41):
            passo_adj = round(1.00 - (k * 0.05), 2)
            
            if not flag_passo_adj:
                if passo_adj > inicio_passo_adj: continue
                flag_passo_adj = True
            
            if passo != 0.00 and passo_adj != 0.00:
                CAMINHO = (
                    f"datasetDM/comb/Z14/"
                    f"Z14_Z{modo}_amp{passo:.2f}_AMP{passo_adj:.2f}.csv"
                )
                DM.guardar_imagens_comb(CAMINHO, 14, modo, passo, passo_adj)