// Interactive LLM Systems Simulators for CMU 11-868 (Fall 2026)
(function () {
  const REGISTRY = {
    'llmsys-zero-mem'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互模拟 · 分布式训练显存账本与 ZeRO-1/2/3 分片对比</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>模型参数量 Φ (Billion)</span><span class="w-val" data-vp>7</span></span><input type="range" min="1" max="70" step="1" value="7" data-p /></label>
          <label class="w-field"><span class="w-field-row"><span>数据并行卡数 N<sub>d</sub></span><span class="w-val" data-vn>8</span></span><input type="range" min="1" max="64" step="1" value="8" data-n /></label>
          <label class="w-field"><span class="w-field-row"><span>ZeRO Stage</span><span class="w-val" data-vs>Stage 2</span></span><input type="range" min="0" max="3" step="1" value="2" data-s /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const pEl = el.querySelector('[data-p]'), nEl = el.querySelector('[data-n]'), sEl = el.querySelector('[data-s]');
      const vp = el.querySelector('[data-vp]'), vn = el.querySelector('[data-vn]'), vs = el.querySelector('[data-vs]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      const STAGES = ['DDP (Stage 0)', 'ZeRO-1 (O_s)', 'ZeRO-2 (O_s+G)', 'ZeRO-3 (O_s+G+P)'];
      function draw() {
        const P = +pEl.value, N = +nEl.value, S = +sEl.value;
        vp.textContent = `${P}B`; vn.textContent = N; vs.textContent = STAGES[S];
        // Mixed precision Adam: 2Φ params + 2Φ grads + 12Φ optimizer states = 16Φ bytes
        const paramGB = (2 * P) / (S >= 3 ? N : 1);
        const gradGB = (2 * P) / (S >= 2 ? N : 1);
        const optGB = (12 * P) / (S >= 1 ? N : 1);
        const totalGB = paramGB + gradGB + optGB;
        const commMult = S === 3 ? '3.0Φ (AllGather×2 + ReduceScatter)' : '2.0Φ (ReduceScatter + AllGather)';
        badge.textContent = totalGB <= 80 ? '单卡 80GB H100 可容纳静态显存' : '超出单卡 80GB，需提升 Stage 或 TP';
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">单卡静态显存总计</div><div class="w-kpi-val" style="color:var(--primary)">${totalGB.toFixed(1)} GB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">参数 / 梯度 / 优化器</div><div class="w-kpi-val">${paramGB.toFixed(1)} / ${gradGB.toFixed(1)} / ${optGB.toFixed(1)} GB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">每步集合通信量</div><div class="w-kpi-val">${commMult}</div></div>
        `;
      }
      [pEl, nEl, sEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'llmsys-quant-sim'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互模拟 · 权重量化显存压缩与 Decode 带宽吞吐估算</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>模型参数量 (Billion)</span><span class="w-val" data-vp>70</span></span><input type="range" min="7" max="120" step="1" value="70" data-p /></label>
          <label class="w-field"><span class="w-field-row"><span>权重位宽 (bits)</span><span class="w-val" data-vb>4</span></span><input type="range" min="2" max="16" step="2" value="4" data-b /></label>
          <label class="w-field"><span class="w-field-row"><span>分组大小 Group Size</span><span class="w-val" data-vg>128</span></span><input type="range" min="32" max="256" step="32" value="128" data-g /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const pEl = el.querySelector('[data-p]'), bEl = el.querySelector('[data-b]'), gEl = el.querySelector('[data-g]');
      const vp = el.querySelector('[data-vp]'), vb = el.querySelector('[data-vb]'), vg = el.querySelector('[data-vg]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const P = +pEl.value, B = +bEl.value, G = +gEl.value;
        vp.textContent = `${P}B`; vb.textContent = `${B}-bit`; vg.textContent = G;
        const effBits = B === 16 ? 16 : (B + (16 + B) / G);
        const memGB = P * effBits / 8;
        const fp16GB = P * 2;
        const speedup = fp16GB / memGB;
        const h100Tps = 3350 / memGB; // 3.35 TB/s HBM3 single-stream upper bound
        badge.textContent = `有效位宽 ${effBits.toFixed(2)} bits/param · 压缩比 ${speedup.toFixed(2)}×`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">量化权重显存</div><div class="w-kpi-val" style="color:var(--primary)">${memGB.toFixed(1)} GB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">相对 FP16 显存节省</div><div class="w-kpi-val">${(fp16GB - memGB).toFixed(1)} GB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">H100 B=1 理论极限</div><div class="w-kpi-val">${h100Tps.toFixed(1)} tok/s</div></div>
        `;
      }
      [pEl, bEl, gEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'llmsys-kv-paged'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互模拟 · PagedAttention KV 显存预算与最大并发批大小</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>可用 KV 显存 (GB)</span><span class="w-val" data-vm>32</span></span><input type="range" min="8" max="128" step="4" value="32" data-m /></label>
          <label class="w-field"><span class="w-field-row"><span>平均序列长度 (tokens)</span><span class="w-val" data-vl>4096</span></span><input type="range" min="512" max="32768" step="512" value="4096" data-l /></label>
          <label class="w-field"><span class="w-field-row"><span>GQA KV Heads (Llama-8B=8)</span><span class="w-val" data-vh>8</span></span><input type="range" min="2" max="32" step="2" value="8" data-h /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const mEl = el.querySelector('[data-m]'), lEl = el.querySelector('[data-l]'), hEl = el.querySelector('[data-h]');
      const vm = el.querySelector('[data-vm]'), vl = el.querySelector('[data-vl]'), vh = el.querySelector('[data-vh]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const M = +mEl.value, L = +lEl.value, H = +hEl.value;
        vm.textContent = `${M} GB`; vl.textContent = L; vh.textContent = H;
        // 32 layers, head_dim=128, K+V=2, fp16=2 bytes
        const bytesPerTok = 2 * 32 * H * 128 * 2;
        const seqMB = (bytesPerTok * L) / (1024 * 1024);
        const maxBatch = Math.floor((M * 1024) / seqMB);
        const blockKB = (bytesPerTok * 16) / 1024;
        const wastePct = (8 / L) * 100;
        badge.textContent = `每 16-token Block 占 ${blockKB.toFixed(0)} KB · 内部碎片仅约 ${wastePct.toFixed(2)}%`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">单请求 KV Cache</div><div class="w-kpi-val" style="color:var(--primary)">${seqMB.toFixed(1)} MB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">最大并发请求数</div><div class="w-kpi-val">${maxBatch}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">每 Token KV 开销</div><div class="w-kpi-val">${(bytesPerTok / 1024).toFixed(0)} KB/tok</div></div>
        `;
      }
      [mEl, lEl, hEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'llmsys-pd-disagg'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互模拟 · Prefill / Decode 分离集群配比与 Goodput 平衡</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>输入 Prompt 长度 (tokens)</span><span class="w-val" data-vi>2048</span></span><input type="range" min="256" max="8192" step="256" value="2048" data-i /></label>
          <label class="w-field"><span class="w-field-row"><span>输出 Decode 长度 (tokens)</span><span class="w-val" data-vo>512</span></span><input type="range" min="64" max="2048" step="64" value="512" data-o /></label>
          <label class="w-field"><span class="w-field-row"><span>总 GPU 数量</span><span class="w-val" data-vg>16</span></span><input type="range" min="4" max="64" step="4" value="16" data-g /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const iEl = el.querySelector('[data-i]'), oEl = el.querySelector('[data-o]'), gEl = el.querySelector('[data-g]');
      const vi = el.querySelector('[data-vi]'), vo = el.querySelector('[data-vo]'), vg = el.querySelector('[data-vg]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const I = +iEl.value, O = +oEl.value, G = +gEl.value;
        vi.textContent = I; vo.textContent = O; vg.textContent = G;
        // Relative GPU-seconds per request: Prefill compute-bound ~ I/6000 s/GPU, Decode mem-bound ~ O/1200 s/GPU (batched)
        const pCost = I / 6000;
        const dCost = O / 1200;
        const pRatio = pCost / (pCost + dCost);
        const pGpus = Math.max(1, Math.min(G - 1, Math.round(G * pRatio)));
        const dGpus = G - pGpus;
        const rps = Math.min(pGpus / pCost, dGpus / dCost);
        badge.textContent = `推荐 P:D 实例配比 ${pGpus}P : ${dGpus}D`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">Prefill / Decode 算力比</div><div class="w-kpi-val">${(pRatio * 100).toFixed(0)}% / ${((1 - pRatio) * 100).toFixed(0)}%</div></div>
          <div class="w-kpi"><div class="w-kpi-label">建议节点分配</div><div class="w-kpi-val" style="color:var(--primary)">${pGpus}P + ${dGpus}D</div></div>
          <div class="w-kpi"><div class="w-kpi-label">系统稳态吞吐估算</div><div class="w-kpi-val">${rps.toFixed(1)} req/s</div></div>
        `;
      }
      [iEl, oEl, gEl].forEach(i => i.addEventListener('input', draw));
      draw();
    }
  };

  function mountAll() {
    document.querySelectorAll('[data-widget]').forEach(el => {
      const fn = REGISTRY[el.dataset.widget];
      if (fn && !el.dataset.mounted) {
        el.dataset.mounted = '1';
        fn(el);
      }
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mountAll);
  else mountAll();
})();
