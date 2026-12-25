import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Activity, Bell, ChevronDown, CloudRain, CloudSun, Database, Droplets, Gauge, MapPin, RefreshCw, Wind } from 'lucide-react';

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000';
const SERIES_COLORS = ['#328fc0', '#47ad9f', '#e5ad45', '#d77c4f', '#9879c9', '#607c91'];
const fmt = (date, options = {}) => date ? new Intl.DateTimeFormat('vi-VN', { timeZone: 'Asia/Ho_Chi_Minh', ...options }).format(new Date(date)) : '—';
const mm = value => `${Number(value || 0).toFixed(1)} mm/h`;
const levelClass = value => value >= 25 ? 'vheavy' : value >= 10 ? 'heavy' : value >= 5 ? 'moderate' : value >= .1 ? 'light' : 'dry';

function loadLeaflet() {
  if (window.L) return Promise.resolve(window.L);
  if (window.__leafletPromise) return window.__leafletPromise;
  window.__leafletPromise = new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = 'https://unpkg.com/leaflet@1.9.4/dist/leaflet.js';
    script.onload = () => resolve(window.L);
    script.onerror = () => reject(new Error('Không tải được thư viện bản đồ.'));
    document.head.appendChild(script);
  });
  return window.__leafletPromise;
}

function RainMap({ rows, areas, onSelect }) {
  const elementRef = useRef(null);
  const mapRef = useRef(null);
  const markersRef = useRef(null);
  const [ready, setReady] = useState(false);
  const [mapError, setMapError] = useState('');

  useEffect(() => {
    let cancelled = false;
    let map;
    loadLeaflet().then(L => {
      if (cancelled || !elementRef.current) return;
      map = L.map(elementRef.current, { scrollWheelZoom: false }).setView([16.045, 108.13], 11);
      L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        maxZoom: 19,
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
      }).addTo(map);
      mapRef.current = map;
      markersRef.current = L.layerGroup().addTo(map);
      setReady(true);
      window.setTimeout(() => map.invalidateSize(), 100);
    }).catch(error => setMapError(error.message));
    return () => {
      cancelled = true;
      if (map) map.remove();
      mapRef.current = null;
      markersRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!ready || !window.L || !markersRef.current) return;
    const L = window.L;
    markersRef.current.clearLayers();
    for (const area of areas) {
      const prediction = rows.find(row => row.grid_id === area.grid_id);
      if (!prediction) continue;
      const color = {
        dry: '#7893a0', light: '#299bcf', moderate: '#d89d2d',
        heavy: '#d86e3a', vheavy: '#bd3f50',
      }[levelClass(prediction.predicted_rain_mm_h)];
      L.circleMarker([area.latitude, area.longitude], {
        radius: 8, color: '#fff', weight: 2, fillColor: color, fillOpacity: .95,
      })
        .bindTooltip(area.name, { permanent: true, direction: 'top', offset: [0, -6], className: 'area-tooltip' })
        .bindPopup(`<b>${area.name}</b><br/>${mm(prediction.predicted_rain_mm_h)}<br/><small>Hợp lệ lúc ${fmt(prediction.target_datetime, { hour: '2-digit', minute: '2-digit' })}</small>`)
        .on('click', () => onSelect(prediction))
        .addTo(markersRef.current);
    }
  }, [areas, onSelect, ready, rows]);

  return <div className="map-wrap">
    <div ref={elementRef} className="leaflet-map" aria-label="Bản đồ Đà Nẵng với dự báo tại tám địa điểm" />
    {mapError && <div className="map-error">{mapError} · Kiểm tra kết nối mạng để tải bản đồ OpenStreetMap.</div>}
    <div className="map-legend"><span><i className="dry"/>Không mưa</span><span><i className="light"/>Nhỏ &lt; 5</span><span><i className="moderate"/>Vừa 5–10</span><span><i className="heavy"/>Lớn 10–25</span><span><i className="vheavy"/>Rất lớn ≥ 25 mm/h</span></div>
  </div>;
}

function HistoryChart({ runs, areas, days }) {
  const series = useMemo(() => {
    const groups = new Map();
    for (const area of areas) {
      const group = groups.get(area.grid_id) || { grid_id: area.grid_id, names: [] };
      group.names.push(area.name);
      groups.set(area.grid_id, group);
    }
    const orderedRuns = [...runs].sort((a, b) => new Date(a.target_datetime) - new Date(b.target_datetime));
    return [...groups.values()].map((group, index) => ({
      ...group,
      color: SERIES_COLORS[index % SERIES_COLORS.length],
      points: orderedRuns.flatMap(run => {
        const prediction = run.predictions.find(row => row.grid_id === group.grid_id);
        return prediction ? [{ time: run.target_datetime, value: prediction.predicted_rain_mm_h, runId: run.run_id }] : [];
      }),
    }));
  }, [areas, runs]);

  if (!runs.length) return <div className="empty-chart">Khoảng thời gian này chưa có lượt dự báo được lưu.</div>;
  const times = runs.map(run => new Date(run.target_datetime).getTime());
  const minTime = Math.min(...times), maxTime = Math.max(...times);
  const maxRain = Math.max(5, ...series.flatMap(item => item.points.map(point => point.value)));
  const x = (time, seriesIndex = 0) => maxTime === minTime
    ? 40 + (seriesIndex + .5) * (520 / Math.max(series.length, 1))
    : 30 + (time - minTime) / (maxTime - minTime) * 540;
  const y = value => 178 - value / maxRain * 145;
  const oneRunMessage = runs.length === 1
    ? `Có 1 lần model chạy trong ${days === 1 ? '24 giờ' : `${days} ngày`} này. Mỗi chấm là dự báo mm/h cho một khu vực tại giờ mục tiêu; đây không phải lượng mưa thực đo.`
    : `${runs.length} lần model chạy · mỗi lần lưu dự báo mm/h cho một giờ mục tiêu. Khoảng lọc chỉ lấy các lần đã lưu, không dựng lại dự báo cũ.`;

  return <div className="chart-box">
    <svg viewBox="0 0 600 205" preserveAspectRatio="none" role="img" aria-label="Lịch sử dự báo theo khu vực">
      <line x1="25" y1="178" x2="575" y2="178" stroke="#e3eaf0"/><line x1="25" y1="106" x2="575" y2="106" stroke="#edf1f5" strokeDasharray="4 5"/><line x1="25" y1="34" x2="575" y2="34" stroke="#edf1f5" strokeDasharray="4 5"/>
      {series.map(item => <g key={item.grid_id}>
        {item.points.length > 1 && <polyline points={item.points.map(point => `${x(new Date(point.time).getTime())},${y(point.value)}`).join(' ')} fill="none" stroke={item.color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>}
        {item.points.map(point => <circle key={`${item.grid_id}-${point.runId}`} cx={x(new Date(point.time).getTime(), series.indexOf(item))} cy={y(point.value)} r="5" fill={item.color} stroke="#fff" strokeWidth="1.5"><title>{item.names.join(' - ')} · {fmt(point.time, { dateStyle: 'short', timeStyle: 'short' })}: {mm(point.value)}</title></circle>)}
      </g>)}
    </svg>
    <div className="chart-axis">{runs.length === 1 ? <><span>6 nhóm khu vực</span><span>Cùng giờ mục tiêu {fmt(new Date(minTime), { dateStyle: 'short', timeStyle: 'short' })}</span></> : <><span>{fmt(new Date(minTime), { dateStyle: 'short', timeStyle: 'short' })}</span><span>{fmt(new Date(maxTime), { dateStyle: 'short', timeStyle: 'short' })}</span></>}</div>
    <div className="chart-note">{oneRunMessage}</div>
    <div className="series-legend">{series.map(item => <span key={item.grid_id}><i style={{ background: item.color }}/>{item.names.join(' - ')}</span>)}</div>
  </div>;
}

export default function App() {
  const [latest, setLatest] = useState(null);
  const [history, setHistory] = useState([]);
  const [areas, setAreas] = useState([]);
  const [alerts, setAlerts] = useState([]);
  const [status, setStatus] = useState(null);
  const [selected, setSelected] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [period, setPeriod] = useState('7');

  const load = useCallback(async () => {
    try {
      const [p, h, a, s, locationResponse] = await Promise.all([
        fetch(`${API}/api/predictions/latest`), fetch(`${API}/api/history?days=${period}`),
        fetch(`${API}/api/alerts?limit=30`), fetch(`${API}/api/status`), fetch(`${API}/api/areas`),
      ]);
      for (const response of [p, h, a, s, locationResponse]) if (!response.ok) throw new Error(`API trả mã ${response.status}`);
      const [latestData, historyData, alertData, statusData, areaData] = await Promise.all([p.json(), h.json(), a.json(), s.json(), locationResponse.json()]);
      setLatest(latestData); setHistory(historyData.items); setAlerts(alertData.items); setStatus(statusData); setAreas(areaData.items);
      setSelected(current => latestData.predictions.find(row => row.grid_id === current?.grid_id) || latestData.predictions[0] || null);
      setError('');
    } catch (e) { setError(`Không tải được dashboard (${e.message}). Kiểm tra backend và DATABASE_URL.`); }
  }, [period]);
  useEffect(() => { load(); }, [load]);

  const run = async () => {
    setBusy(true); setError('');
    try { const response = await fetch(`${API}/api/predictions/run`, { method: 'POST' }); const data = await response.json(); if (!response.ok) throw new Error(data.detail || `API trả mã ${response.status}`); await load(); }
    catch (e) { setError(e.message); }
    finally { setBusy(false); }
  };

  const rows = latest?.predictions || [];
  const areaGroups = useMemo(() => rows.map(row => ({
    ...row,
    areaNames: areas.filter(area => area.grid_id === row.grid_id).map(area => area.name),
  })), [areas, rows]);
  const wetAreas = areas.filter(area => rows.find(row => row.grid_id === area.grid_id)?.predicted_rain_mm_h >= .1).length;
  const avg = rows.length ? rows.reduce((sum, row) => sum + row.predicted_rain_mm_h, 0) / rows.length : 0;
  const highest = [...areaGroups].sort((a, b) => b.predicted_rain_mm_h - a.predicted_rain_mm_h)[0];
  const selectedNames = selected ? areas.filter(area => area.grid_id === selected.grid_id).map(area => area.name) : [];

  return <div className="app-shell">
    <aside className="sidebar"><div className="brand"><div className="brand-mark"><CloudRain size={21}/></div><div><b>Rainwatch</b><small>ĐÀ NẴNG · NOWCAST</small></div></div><div className="nav-label">TỔNG QUAN</div><a className="nav-item active"><Gauge size={17}/>Dashboard</a><a className="nav-item" href="#map"><MapPin size={17}/>Bản đồ dự báo</a><a className="nav-item" href="#analysis"><Activity size={17}/>Phân tích khu vực</a><a className="nav-item" href="#alerts"><Bell size={17}/>Cảnh báo <span className="nav-count">{alerts.length}</span></a><div className="nav-label nav-gap">VẬN HÀNH</div><a className="nav-item" href="#system"><Database size={17}/>Dữ liệu & mô hình</a><div className="sidebar-bottom"><div className="status-led"/><div><b>Model đang hoạt động</b><small>{status?.model_version || 'Chưa có trạng thái'}</small></div></div></aside>
    <main className="main"><header className="topbar"><div><div className="crumb">Monitoring <span>/</span> Rainfall overview</div><h1>Tổng quan lượng mưa</h1><p className="subtitle">Dự báo lượng mưa một giờ tiếp theo tại 8 địa điểm, quy về 6 grid model.</p></div><div className="top-actions"><div className="live-chip"><i/> ECMWF IFS</div><button className="refresh-btn" onClick={run} disabled={busy}><RefreshCw size={16} className={busy ? 'spin' : ''}/>{busy ? 'Đang chạy…' : 'Cập nhật dự báo'}</button></div></header>
      {error && <div className="error-banner">{error}</div>}
      <div className="source-note"><CloudSun size={16}/><span>Dữ liệu đầu vào và lượng mưa dự báo đến từ ECMWF IFS qua Open-Meteo, không phải quan trắc trạm mưa độc lập.</span><span className="source-pill">MÔ HÌNH THỜI TIẾT</span></div>
      {status?.forecast_error && <div className="error-banner">Lượt inference gần nhất lỗi: {status.forecast_error}</div>}
      <section className="metric-grid"><Metric icon={<CloudRain/>} label="Khu vực dự báo có mưa" value={`${wetAreas} / ${areas.length || 8}`} detail="Ngưỡng 0,1 mm/h" tone="blue"/><Metric icon={<Droplets/>} label="Lượng mưa TB trên 6 grid" value={rows.length ? mm(avg) : '—'} detail="Dự báo tại giờ hợp lệ" tone="cyan"/><Metric icon={<MapPin/>} label="Khu vực có mưa cao nhất" value={highest ? mm(highest.predicted_rain_mm_h) : '—'} detail={highest?.areaNames.join(' - ') || 'Chưa có dự báo'} tone="orange"/><Metric icon={<Wind/>} label="Giờ dự báo hợp lệ" value={latest?.target_datetime ? fmt(latest.target_datetime, { hour: '2-digit', minute: '2-digit' }) : '—'} detail={latest?.target_datetime ? fmt(latest.target_datetime, { weekday: 'long', day: 'numeric', month: 'long' }) : 'Chạy dự báo để cập nhật'} tone="violet"/></section>
      <section className="content-grid" id="map"><article className="panel map-panel"><PanelHeader title="Bản đồ dự báo lượng mưa" subtitle={latest?.target_datetime ? `Dự báo hợp lệ lúc ${fmt(latest.target_datetime, { dateStyle: 'medium', timeStyle: 'short' })}` : 'Chưa có lượt dự báo'} right={<span className="map-tag"><span/>8 ĐỊA ĐIỂM · 6 GRID</span>}/><RainMap rows={rows} areas={areas} onSelect={setSelected}/></article>
        <article className="panel detail-panel"><PanelHeader title="Chi tiết khu vực" subtitle="Chọn một điểm trên bản đồ"/><div className="selected-grid">{selected ? <><div className={`rain-icon ${levelClass(selected.predicted_rain_mm_h)}`}><CloudRain size={24}/></div><div><small>{selectedNames.join(' - ') || `GRID ${selected.grid_id}`}</small><h2>{mm(selected.predicted_rain_mm_h)}</h2><span className={`severity ${levelClass(selected.predicted_rain_mm_h)}`}>{selected.intensity}</span></div></> : <div className="no-selection">Chưa có dữ liệu. Nhấn “Cập nhật dự báo”.</div>}</div>{selected && <><div className="detail-row"><span>Xác suất có mưa</span><b>{(selected.wet_probability * 100).toFixed(1)}%</b></div><div className="prob-track"><i style={{ width: `${Math.min(100, selected.wet_probability * 100)}%` }}/></div><div className="detail-row"><span>Grid model dùng chung</span><b>{selected.grid_id}</b></div><div className="detail-row"><span>Giờ đầu vào</span><b>{fmt(selected.input_datetime, { hour: '2-digit', minute: '2-digit' })}</b></div><div className="detail-row"><span>Giờ dự báo</span><b>{fmt(selected.target_datetime, { hour: '2-digit', minute: '2-digit' })}</b></div><div className="detail-foot">Dự báo do mô hình tạo · {selected.model_version}</div></>}</article></section>
      <section className="content-grid lower-grid" id="analysis"><article className="panel chart-panel"><PanelHeader title="Các lần dự báo đã lưu" subtitle="Model đã dự báo bao nhiêu mm/h cho giờ mục tiêu ở mỗi lần chạy" right={<select value={period} onChange={e => setPeriod(e.target.value)}><option value="1">24 giờ gần nhất</option><option value="7">7 ngày gần nhất</option><option value="30">30 ngày gần nhất</option></select>}/><HistoryChart runs={history} areas={areas} days={Number(period)}/></article><article className="panel grid-table-panel"><PanelHeader title="So sánh giữa các khu vực" subtitle="Khu vực trùng grid dùng chung một dự báo"/><div className="grid-table"><div className="table-head"><span>KHU VỰC</span><span>DỰ BÁO</span><span>MỨC MƯA</span></div>{areaGroups.length ? areaGroups.map(row => <button className={`table-row ${selected?.grid_id === row.grid_id ? 'chosen' : ''}`} key={row.grid_id} onClick={() => setSelected(row)}><span><i className={`mini-dot ${levelClass(row.predicted_rain_mm_h)}`}/>{row.areaNames.join(' - ') || row.grid_id}</span><b>{mm(row.predicted_rain_mm_h)}</b><em className={`severity ${levelClass(row.predicted_rain_mm_h)}`}>{row.intensity}</em></button>) : <div className="table-empty">Chưa có kết quả dự báo.</div>}</div></article></section>
      <section className="bottom-grid"><article className="panel alert-panel" id="alerts"><PanelHeader title="Cảnh báo gần đây" subtitle="Sinh khi dự báo từ 5 mm/h" right={<Bell size={17} className="muted-icon"/>}/>{alerts.length ? <div className="alerts-list">{alerts.slice(0, 5).map(alert => <div className="alert-row" key={alert.id}><span className={`alert-mark ${alert.severity}`}>!</span><div><b>{alert.message}</b><small>{fmt(alert.created_at, { dateStyle: 'short', timeStyle: 'short' })} · Có hiệu lực {fmt(alert.target_datetime, { hour: '2-digit', minute: '2-digit' })}</small></div></div>)}</div> : <div className="quiet-state"><span>✓</span><div><b>Chưa có cảnh báo</b><small>Chưa có grid nào vượt ngưỡng 5 mm/h.</small></div></div>}</article><article className="panel system-panel" id="system"><PanelHeader title="Tình trạng hệ thống" subtitle="Nguồn dữ liệu và phiên bản mô hình"/><div className="system-lines"><div><span><i className="ok-dot"/>Model inference</span><b>Ready</b></div><div><span><i className="ok-dot"/>Nguồn forecast</span><b>ECMWF IFS</b></div><div><span><i className="muted-dot"/>Lượt inference gần nhất</span><b>{status?.forecast_run_status || 'Chưa chạy'}</b></div><div><span><i className="muted-dot"/>Thu thập archive</span><b>{status?.collection_status || 'Chưa chạy'}</b></div><div><span><i className="muted-dot"/>Archive cập nhật</span><b>{status?.latest_collection_at ? fmt(status.latest_collection_at, { dateStyle: 'short', timeStyle: 'short' }) : '—'}</b></div></div><div className="model-version"><span>MODEL VERSION</span><b>{status?.model_version || '—'}</b><small>Two-stage LightGBM · 52 features · threshold 0,38</small></div></article></section>
      <div className="evaluation-note"><div><b>Kết quả test lịch sử</b><small>102.384 mẫu · threshold mưa 0,1 mm/h · ngưỡng classifier 0,38</small></div><div><span>MAE</span><b>0,170 mm/h</b></div><div><span>RMSE</span><b>0,664 mm/h</b></div><div><span>Wet F1</span><b>0,761</b></div><small className="eval-caveat">Đây là kết quả trên bộ test lưu sẵn; không phải metric đo trên live forecast hiện tại.</small></div>
      <footer>Da Nang Rainwatch <span>·</span> Dự báo mưa không phải cảnh báo ngập. Chưa kết nối dữ liệu quan trắc mưa độc lập.</footer>
    </main>
  </div>;
}

function Metric({ icon, label, value, detail, tone }) { return <article className="metric-card"><div className={`metric-icon ${tone}`}>{icon}</div><div className="metric-copy"><span>{label}</span><strong>{value}</strong><small>{detail}</small></div><ChevronDown size={15} className="metric-chevron"/></article>; }
function PanelHeader({ title, subtitle, right }) { return <div className="panel-head"><div><h3>{title}</h3><p>{subtitle}</p></div>{right}</div>; }
