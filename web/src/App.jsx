import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Activity, Bell, ChevronDown, CloudRain, CloudSun, Database, Droplets, Gauge, MapPin, RefreshCw, Wind } from 'lucide-react';

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000';
const ANALYSIS_PAGE_SIZE = 20;
const SERIES_COLORS = ['#328fc0', '#47ad9f', '#e5ad45', '#d77c4f', '#9879c9', '#607c91'];
const fmt = (date, options = {}) => date ? new Intl.DateTimeFormat('vi-VN', { timeZone: 'Asia/Ho_Chi_Minh', ...options }).format(new Date(date)) : '—';
const mm = value => `${Number(value || 0).toFixed(1)} mm/h`;
const levelClass = value => value >= 20 ? 'vheavy' : value >= 7.5 ? 'heavy' : value >= 2.5 ? 'moderate' : value >= .1 ? 'light' : 'dry';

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
    <div className="map-legend"><span><i className="dry"/>Không mưa</span><span><i className="light"/>Nhỏ &lt; 2.5</span><span><i className="moderate"/>Vừa 2.5–7.5</span><span><i className="heavy"/>Lớn 7.5–20</span><span><i className="vheavy"/>Rất lớn ≥ 20 mm/h</span></div>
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
        const prediction = Array.isArray(run.predictions) ? run.predictions.find(row => row.grid_id === group.grid_id) : null;
        return prediction ? [{ time: run.target_datetime, value: prediction.predicted_rain_mm_h, runId: run.run_id }] : [];
      }),
    }));
  }, [areas, runs]);

  if (!runs.length) return <div className="empty-chart">Khoảng thời gian này chưa có lượt dự báo được lưu.</div>;
  if (!series.some(item => item.points.length)) return <div className="analysis-empty"><b>Có lịch sử nhưng response không có dự báo theo grid</b><span>API /api/history cần trả mỗi lượt chạy kèm mảng predictions. Kiểm tra backend đang chạy phiên bản mới nhất rồi tải lại.</span></div>;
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
        {item.points.map(point => {
          const pointX = x(new Date(point.time).getTime(), series.indexOf(item));
          const pointY = y(point.value);
          return <g key={`${item.grid_id}-${point.runId}`}>
            <circle cx={pointX} cy={pointY} r="5" fill={item.color} stroke="#fff" strokeWidth="1.5"><title>{item.names.join(' - ')} · {fmt(point.time, { dateStyle: 'short', timeStyle: 'short' })}: {mm(point.value)}</title></circle>
            <text className="chart-point-label" textAnchor="middle" x={pointX} y={pointY - 9}>{Number(point.value).toFixed(1)}</text>
          </g>;
        })}
      </g>)}
    </svg>
    <div className="chart-axis">{runs.length === 1 ? <><span>6 nhóm khu vực</span><span>Cùng giờ mục tiêu {fmt(new Date(minTime), { dateStyle: 'short', timeStyle: 'short' })}</span></> : <><span>{fmt(new Date(minTime), { dateStyle: 'short', timeStyle: 'short' })}</span><span>{fmt(new Date(maxTime), { dateStyle: 'short', timeStyle: 'short' })}</span></>}</div>
    <div className="chart-note">{oneRunMessage}</div>
    <div className="series-legend">{series.map(item => <span key={item.grid_id}><i style={{ background: item.color }}/>{item.names.join(' - ')}</span>)}</div>
  </div>;
}

function WeatherArchiveChart({ items, areas }) {
  const groups = useMemo(() => {
    const byGrid = new Map();
    for (const area of areas) {
      const group = byGrid.get(area.grid_id) || { grid_id: area.grid_id, names: [], points: [] };
      group.names.push(area.name);
      byGrid.set(area.grid_id, group);
    }
    for (const item of items) byGrid.get(item.grid_id)?.points.push(item);
    return [...byGrid.values()].map((group, index) => ({ ...group, color: SERIES_COLORS[index % SERIES_COLORS.length], points: group.points.filter(point => point.rain_mm_h != null).sort((a, b) => new Date(a.datetime) - new Date(b.datetime)) }));
  }, [areas, items]);
  if (!items.length) return <div className="analysis-empty"><b>Khoảng thời gian này chưa có bản ghi archive</b><span>API đã phản hồi thành công nhưng không tìm thấy weather_data cho bộ lọc hiện tại. Thử chọn 7 hoặc 30 ngày, hoặc kiểm tra tiến trình thu thập archive.</span><small>Nguồn: ECMWF IFS archive · đơn vị: mm/h</small></div>;
  const validRainCount = groups.reduce((count, group) => count + group.points.length, 0);
  if (!validRainCount) return <div className="analysis-empty"><b>Có {items.length.toLocaleString('vi-VN')} bản ghi archive nhưng chưa có giá trị mưa</b><span>Các bản ghi trong weather_data có rain = null nên không thể vẽ đường lượng mưa. Đây là dữ liệu thiếu, không được hiểu là 0 mm/h.</span><small>Nguồn: ECMWF IFS archive · dữ liệu quan trắc độc lập chưa kết nối</small></div>;
  const times = items.map(item => new Date(item.datetime).getTime());
  const minTime = Math.min(...times), maxTime = Math.max(...times);
  const maxRain = Math.max(5, ...items.map(item => Number(item.rain_mm_h || 0)));
  const x = (time, seriesIndex) => maxTime === minTime ? 40 + (seriesIndex + .5) * (520 / Math.max(groups.length, 1)) : 30 + (time - minTime) / (maxTime - minTime) * 540;
  const y = value => 178 - value / maxRain * 145;
  return <div className="chart-box">
    <svg viewBox="0 0 600 205" preserveAspectRatio="none" role="img" aria-label="Lượng mưa trong ECMWF archive theo khu vực">
      <line x1="25" y1="178" x2="575" y2="178" stroke="#e3eaf0"/><line x1="25" y1="106" x2="575" y2="106" stroke="#edf1f5" strokeDasharray="4 5"/><line x1="25" y1="34" x2="575" y2="34" stroke="#edf1f5" strokeDasharray="4 5"/>
      {groups.map((group, index) => <g key={group.grid_id}>
        {group.points.length > 1 && <polyline points={group.points.map(point => `${x(new Date(point.datetime).getTime(), index)},${y(point.rain_mm_h)}`).join(' ')} fill="none" stroke={group.color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>}
        {group.points.map(point => {
          const pointX = x(new Date(point.datetime).getTime(), index);
          const pointY = y(point.rain_mm_h);
          return <g key={`${group.grid_id}-${point.datetime}`}>
            <circle cx={pointX} cy={pointY} r="3.5" fill={group.color}><title>{group.names.join(' - ')} · {fmt(point.datetime, { dateStyle: 'short', timeStyle: 'short' })}: {mm(point.rain_mm_h)}</title></circle>
            <text className="chart-point-label" textAnchor="middle" x={pointX} y={pointY - 8}>{Number(point.rain_mm_h).toFixed(1)}</text>
          </g>;
        })}
      </g>)}
    </svg>
    <div className="chart-axis"><span>{fmt(new Date(minTime), { dateStyle: 'short', timeStyle: 'short' })}</span><span>{fmt(new Date(maxTime), { dateStyle: 'short', timeStyle: 'short' })}</span></div>
    <div className="chart-note">Đây là ECMWF weather archive lưu trong weather_data, không phải số đo trạm. Giá trị thiếu được giữ là thiếu.</div>
    <div className="series-legend">{groups.map(group => <span key={group.grid_id}><i style={{ background: group.color }}/>{group.names.join(' - ')}</span>)}</div>
  </div>;
}

function ComparisonTable({ items }) {
  if (!items.length) return <div className="analysis-empty"><b>Chưa có lượt dự báo để đối chiếu</b><span>Cần có ít nhất một lượt inference đã lưu trong khoảng thời gian và khu vực đã chọn. Chạy “Cập nhật dự báo” để tạo lượt mới.</span><small>So sánh archive không phải đánh giá sai số với mưa thực đo.</small></div>;
  return <div className="comparison-wrap">
    <div className="comparison-table"><div className="comparison-head"><span>GIỜ MỤC TIÊU</span><span>KHU VỰC</span><span>DỰ BÁO</span><span>ARCHIVE ECMWF</span><span>TRẠNG THÁI</span></div>
      {items.map((item, index) => <div className="comparison-row" key={`${item.run_id}-${item.grid_id}-${index}`}><span>{fmt(item.target_datetime, { dateStyle: 'short', timeStyle: 'short' })}</span><span>{item.area_names?.join(' - ') || item.grid_id}</span><b>{mm(item.predicted_rain_mm_h)}</b><span>{item.weather_archive_rain_mm_h == null ? 'Chưa có dữ liệu' : mm(item.weather_archive_rain_mm_h)}</span><em>{item.evaluation_status === 'archive_available_not_observation' ? `Chênh lệch ${mm(item.archive_difference_mm_h)}` : 'Đang chờ archive'}</em></div>)}
    </div>
  </div>;
}

export default function App() {
  const [summary, setSummary] = useState(null);
  const [latest, setLatest] = useState(null);
  const [analysisMode, setAnalysisMode] = useState('forecast');
  const [analysisItems, setAnalysisItems] = useState([]);
  const [analysisTotal, setAnalysisTotal] = useState(0);
  const [analysisOffset, setAnalysisOffset] = useState(0);
  const [analysisNote, setAnalysisNote] = useState('');
  const [analysisError, setAnalysisError] = useState('');
  const [analysisBusy, setAnalysisBusy] = useState(false);
  const [analysisGrid, setAnalysisGrid] = useState('');
  const [areas, setAreas] = useState([]);
  const [alerts, setAlerts] = useState([]);
  const [alertTotal, setAlertTotal] = useState(0);
  const [alertOffset, setAlertOffset] = useState(0);
  const [alertGrid, setAlertGrid] = useState('');
  const [alertSeverity, setAlertSeverity] = useState('');
  const [alertStart, setAlertStart] = useState('');
  const [alertEnd, setAlertEnd] = useState('');
  const [detail, setDetail] = useState(null);
  const [selected, setSelected] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [period, setPeriod] = useState('7');
  const [refreshKey, setRefreshKey] = useState(0);

  const loadDashboard = useCallback(async () => {
    try {
      const [summaryResponse, locationResponse] = await Promise.all([
        fetch(`${API}/api/dashboard/summary`), fetch(`${API}/api/areas`),
      ]);
      for (const response of [summaryResponse, locationResponse]) if (!response.ok) throw new Error(`API trả mã ${response.status}`);
      const [summaryData, areaData] = await Promise.all([summaryResponse.json(), locationResponse.json()]);
      const latestData = summaryData.latest_prediction || { predictions: [] };
      setSummary(summaryData); setLatest(latestData); setAreas(areaData.items);
      setSelected(current => latestData.predictions.find(row => row.grid_id === current?.grid_id) || latestData.predictions[0] || null);
      setError('');
    } catch (e) { setError(`Không tải được dashboard (${e.message}). Kiểm tra backend và DATABASE_URL.`); }
  }, []);
  useEffect(() => { loadDashboard(); }, [loadDashboard]);

  useEffect(() => {
    const params = new URLSearchParams({ limit: String(ANALYSIS_PAGE_SIZE), offset: String(analysisOffset), days: period });
    if (analysisGrid) params.set('grid_id', analysisGrid);
    const route = analysisMode === 'weather' ? 'weather/history' : analysisMode === 'compare' ? 'predictions/compare' : 'history';
    let cancelled = false;
    setAnalysisBusy(true); setAnalysisError('');
    fetch(`${API}/api/${route}?${params}`)
      .then(async response => { const data = await response.json(); if (!response.ok) throw new Error(data.detail || `API trả mã ${response.status}`); return data; })
      .then(data => { if (!cancelled) { setAnalysisItems(data.items || []); setAnalysisTotal(data.total_count || 0); setAnalysisNote(data.note || ''); } })
      .catch(reason => { if (!cancelled) { setAnalysisItems([]); setAnalysisTotal(0); setAnalysisNote(''); setAnalysisError(`Không tải được API ${route}: ${reason.message}. Kiểm tra backend đang chạy đúng phiên bản và VITE_API_URL.`); } })
      .finally(() => { if (!cancelled) setAnalysisBusy(false); });
    return () => { cancelled = true; };
  }, [analysisGrid, analysisMode, analysisOffset, period, refreshKey]);

  useEffect(() => {
    const params = new URLSearchParams({ limit: '20', offset: String(alertOffset) });
    if (alertGrid) params.set('grid_id', alertGrid);
    if (alertSeverity) params.set('severity', alertSeverity);
    if (alertStart) params.set('start_date', alertStart);
    if (alertEnd) params.set('end_date', alertEnd);
    let cancelled = false;
    fetch(`${API}/api/alerts?${params}`)
      .then(async response => { const data = await response.json(); if (!response.ok) throw new Error(data.detail || `API trả mã ${response.status}`); return data; })
      .then(data => { if (!cancelled) { setAlerts(data.items || []); setAlertTotal(data.total_count || 0); } })
      .catch(reason => { if (!cancelled) setError(`Không tải được lịch sử cảnh báo: ${reason.message}`); });
    return () => { cancelled = true; };
  }, [alertEnd, alertGrid, alertOffset, alertSeverity, refreshKey]);

  useEffect(() => {
    if (!selected?.grid_id) { setDetail(null); return undefined; }
    let cancelled = false;
    fetch(`${API}/api/grids/${encodeURIComponent(selected.grid_id)}`)
      .then(async response => { const data = await response.json(); if (!response.ok) throw new Error(data.detail || `API trả mã ${response.status}`); return data; })
      .then(data => { if (!cancelled) setDetail(data); })
      .catch(() => { if (!cancelled) setDetail(null); });
    return () => { cancelled = true; };
  }, [refreshKey, selected?.grid_id]);

  const run = async () => {
    setBusy(true); setError('');
    try { const response = await fetch(`${API}/api/predictions/run`, { method: 'POST' }); const data = await response.json(); if (!response.ok) throw new Error(data.detail || `API trả mã ${response.status}`); await loadDashboard(); setRefreshKey(value => value + 1); }
    catch (e) { setError(e.message); }
    finally { setBusy(false); }
  };

  const rows = latest?.predictions || [];
  const areaGroups = useMemo(() => rows.map(row => ({
    ...row,
    areaNames: areas.filter(area => area.grid_id === row.grid_id).map(area => area.name),
  })), [areas, rows]);
  const wetAreas = areas.filter(area => rows.find(row => row.grid_id === area.grid_id)?.predicted_wet).length;
  const avg = rows.length ? rows.reduce((sum, row) => sum + row.predicted_rain_mm_h, 0) / rows.length : 0;
  const highest = [...areaGroups].sort((a, b) => b.predicted_rain_mm_h - a.predicted_rain_mm_h)[0];
  const selectedNames = detail?.area_names || (selected ? areas.filter(area => area.grid_id === selected.grid_id).map(area => area.name) : []);
  const gridGroups = [...new Map(areas.map(area => [area.grid_id, { grid_id: area.grid_id, label: areas.filter(item => item.grid_id === area.grid_id).map(item => item.name).join(' - ') }])).values()];
  return <div className="app-shell">
    <aside className="sidebar"><div className="brand"><div className="brand-mark"><CloudRain size={21}/></div><div><b>Rainwatch</b><small>ĐÀ NẴNG · NOWCAST</small></div></div><div className="nav-label">TỔNG QUAN</div><a className="nav-item active"><Gauge size={17}/>Dashboard</a><a className="nav-item" href="#map"><MapPin size={17}/>Bản đồ dự báo</a><a className="nav-item" href="#analysis"><Activity size={17}/>Phân tích khu vực</a><a className="nav-item" href="#alerts"><Bell size={17}/>Cảnh báo <span className="nav-count">{alertTotal}</span></a><div className="nav-label nav-gap">VẬN HÀNH</div><a className="nav-item" href="#system"><Database size={17}/>Dữ liệu & mô hình</a><div className="sidebar-bottom"><div className="status-led"/><div><b>Model đang hoạt động</b><small>{summary?.model_version || 'Chưa có trạng thái'}</small></div></div></aside>
    <main className="main"><header className="topbar"><div><div className="crumb">Monitoring <span>/</span> Rainfall overview</div><h1>Tổng quan lượng mưa</h1><p className="subtitle">Dự báo lượng mưa một giờ tiếp theo tại 8 địa điểm, quy về 6 grid model.</p></div><div className="top-actions"><div className="live-chip"><i/> ECMWF IFS</div><button className="refresh-btn" onClick={run} disabled={busy}><RefreshCw size={16} className={busy ? 'spin' : ''}/>{busy ? 'Đang chạy…' : 'Cập nhật dự báo'}</button></div></header>
      {error && <div className="error-banner">{error}</div>}
      {summary?.forecast_run_error && <div className="error-banner">Lượt inference gần nhất lỗi: {summary.forecast_run_error}</div>}
      <div className="source-note"><CloudSun size={16}/><span>ECMWF forecast là dữ liệu mô hình. weather_data bên dưới là ECMWF archive, chưa có quan trắc trạm độc lập.</span><span className="source-pill">FORECAST ≠ QUAN TRẮC</span></div>
      <section className="metric-grid"><Metric icon={<CloudRain/>} label="Khu vực dự báo có mưa" value={`${wetAreas} / ${areas.length || 8}`} detail={`Từ ${summary?.grid_count || 0} grid model`} tone="blue"/><Metric icon={<Droplets/>} label="Lượng mưa dự báo cao nhất" value={summary?.max_predicted_rain_mm_h != null ? mm(summary.max_predicted_rain_mm_h) : '—'} detail={summary?.highest_area_names?.join(' - ') || 'Chưa có dự báo'} tone="cyan"/><Metric icon={<Bell/>} label="Cảnh báo lượt gần nhất" value={String(summary?.latest_run_alert_count || 0)} detail="Theo grid và ngưỡng cảnh báo" tone="orange"/><Metric icon={<Wind/>} label="Giờ dự báo hợp lệ" value={latest?.target_datetime ? fmt(latest.target_datetime, { hour: '2-digit', minute: '2-digit' }) : '—'} detail={latest?.target_datetime ? fmt(latest.target_datetime, { weekday: 'long', day: 'numeric', month: 'long' }) : 'Chạy dự báo để cập nhật'} tone="violet"/></section>
      <section className="content-grid" id="map"><article className="panel map-panel"><PanelHeader title="Bản đồ dự báo lượng mưa" subtitle={latest?.target_datetime ? `Dự báo hợp lệ lúc ${fmt(latest.target_datetime, { dateStyle: 'medium', timeStyle: 'short' })}` : 'Chưa có lượt dự báo'} right={<span className="map-tag"><span/>8 ĐỊA ĐIỂM · 6 GRID</span>}/><RainMap rows={rows} areas={areas} onSelect={setSelected}/></article>
        <article className="panel detail-panel"><PanelHeader title="Chi tiết khu vực" subtitle="Chi tiết được tải từ API grid"/><div className="selected-grid">{selected ? <><div className={`rain-icon ${levelClass(selected.predicted_rain_mm_h)}`}><CloudRain size={24}/></div><div><small>{selectedNames.join(' - ') || `GRID ${selected.grid_id}`}</small><h2>{mm(selected.predicted_rain_mm_h)}</h2><span className={`severity ${levelClass(selected.predicted_rain_mm_h)}`}>{selected.intensity}</span></div></> : <div className="no-selection">Chưa có dữ liệu. Nhấn “Cập nhật dự báo”.</div>}</div>{selected && <><div className="detail-row"><span>Xác suất có mưa</span><b>{(selected.wet_probability * 100).toFixed(1)}%</b></div><div className="prob-track"><i style={{ width: `${Math.min(100, selected.wet_probability * 100)}%` }}/></div><div className="detail-row"><span>Grid model dùng chung</span><b>{selected.grid_id}</b></div><div className="detail-row"><span>Weather archive gần nhất</span><b>{detail?.latest_weather_archive?.rain_mm_h == null ? 'Chưa có dữ liệu' : mm(detail.latest_weather_archive.rain_mm_h)}</b></div><div className="detail-row"><span>Thời điểm archive</span><b>{detail?.latest_weather_archive?.datetime ? fmt(detail.latest_weather_archive.datetime, { dateStyle: 'short', timeStyle: 'short' }) : '—'}</b></div><div className="detail-row"><span>Quan trắc độc lập</span><b>Chưa kết nối</b></div><div className="detail-row"><span>Cảnh báo của grid</span><b>{detail?.alert_total_count ?? '—'}</b></div><div className="detail-foot">Giờ dự báo {fmt(selected.target_datetime, { hour: '2-digit', minute: '2-digit' })} · {selected.model_version}</div></>}</article></section>
      <section className="content-grid lower-grid" id="analysis"><article className="panel chart-panel"><PanelHeader title={analysisMode === 'forecast' ? 'Lịch sử dự báo' : analysisMode === 'weather' ? 'Lịch sử lượng mưa lưu trữ' : 'So sánh lượng mưa dự báo và lưu trữ'} subtitle={analysisMode === 'forecast' ? 'Mỗi run là dự báo cho giờ mục tiêu ở tối đa 6 grid' : analysisMode === 'weather' ? 'Dữ liệu đã thu thập trong weather_data, không phải quan trắc trạm' : 'Đối chiếu hai chuỗi model; chưa thể đánh giá sai số với quan trắc'} right={<div className="analysis-controls"><select value={analysisMode} onChange={event => { setAnalysisMode(event.target.value); setAnalysisOffset(0); }}><option value="forecast">Lịch sử dự báo</option><option value="weather">Lượng mưa lưu trữ</option><option value="compare">So sánh lượng mưa</option></select><select value={analysisGrid} onChange={event => { setAnalysisGrid(event.target.value); setAnalysisOffset(0); }}><option value="">Tất cả khu vực</option>{gridGroups.map(group => <option key={group.grid_id} value={group.grid_id}>{group.label}</option>)}</select><select value={period} onChange={event => { setPeriod(event.target.value); setAnalysisOffset(0); }}><option value="1">24 giờ</option><option value="7">7 ngày</option><option value="30">30 ngày</option></select></div>}/>
        <div className="analysis-result-count">{analysisBusy ? 'Đang tải từ API…' : `${analysisTotal.toLocaleString('vi-VN')} bản ghi phù hợp`}</div>
        {analysisBusy ? <div className="empty-chart">Đang tải dữ liệu…</div> : analysisError ? <div className="analysis-empty analysis-empty-error"><b>Không tải được dữ liệu của tab này</b><span>{analysisError}</span></div> : analysisMode === 'forecast' ? <HistoryChart runs={analysisItems} areas={areas} days={Number(period)}/> : analysisMode === 'weather' ? <WeatherArchiveChart items={analysisItems} areas={areas}/> : <ComparisonTable items={analysisItems}/>}
        {analysisNote && <div className="chart-note">{analysisNote}</div>}
        <Pager offset={analysisOffset} limit={ANALYSIS_PAGE_SIZE} total={analysisTotal} onPageChange={page => setAnalysisOffset((page - 1) * ANALYSIS_PAGE_SIZE)}/>
      </article><article className="panel grid-table-panel"><PanelHeader title="So sánh giữa các khu vực" subtitle="Khu vực trùng grid dùng chung một dự báo"/><div className="grid-table"><div className="table-head"><span>KHU VỰC</span><span>DỰ BÁO</span><span>MỨC MƯA</span></div>{areaGroups.length ? areaGroups.map(row => <button className={`table-row ${selected?.grid_id === row.grid_id ? 'chosen' : ''}`} key={row.grid_id} onClick={() => setSelected(row)}><span><i className={`mini-dot ${levelClass(row.predicted_rain_mm_h)}`}/>{row.areaNames.join(' - ') || row.grid_id}</span><b>{mm(row.predicted_rain_mm_h)}</b><em className={`severity ${levelClass(row.predicted_rain_mm_h)}`}>{row.intensity}</em></button>) : <div className="table-empty">Chưa có kết quả dự báo.</div>}</div></article></section>
      <section className="bottom-grid"><article className="panel alert-panel" id="alerts"><PanelHeader title="Lịch sử cảnh báo" subtitle={`${alertTotal} cảnh báo · ${alerts.filter(alert => alert.status === 'active').length} còn hiệu lực trong trang`} right={<div className="alert-controls"><select value={alertGrid} onChange={event => { setAlertGrid(event.target.value); setAlertOffset(0); }}><option value="">Tất cả grid</option>{gridGroups.map(group => <option key={group.grid_id} value={group.grid_id}>{group.label}</option>)}</select><select value={alertSeverity} onChange={event => { setAlertSeverity(event.target.value); setAlertOffset(0); }}><option value="">Mọi mức độ</option><option value="warning">Cảnh báo</option><option value="high">Cao</option><option value="very_high">Rất cao</option></select></div>}/>
        <div className="alert-date-controls"><label>Từ <input type="date" value={alertStart} onChange={event => { setAlertStart(event.target.value); setAlertOffset(0); }}/></label><label>Đến <input type="date" value={alertEnd} onChange={event => { setAlertEnd(event.target.value); setAlertOffset(0); }}/></label></div>
        {alerts.length ? <div className="alerts-list">{alerts.map(alert => <div className="alert-row" key={alert.id}><span className={`alert-mark ${alert.severity}`}>!</span><div><b>{alert.message}</b><small>{fmt(alert.created_at, { dateStyle: 'short', timeStyle: 'short' })} · {alert.status === 'active' ? 'Đang hiệu lực' : 'Đã hết hiệu lực'} · Dự báo {fmt(alert.target_datetime, { dateStyle: 'short', timeStyle: 'short' })}</small></div></div>)}</div> : <div className="quiet-state"><span>✓</span><div><b>Không có cảnh báo phù hợp</b><small>Thử đổi bộ lọc hoặc khoảng thời gian.</small></div></div>}
        <Pager offset={alertOffset} limit={20} total={alertTotal} onPageChange={page => setAlertOffset((page - 1) * 20)}/>
      </article><article className="panel system-panel" id="system"><PanelHeader title="Tình trạng hệ thống" subtitle="Nguồn dữ liệu và phiên bản mô hình"/><div className="system-lines"><div><span><i className={summary?.system_status === 'degraded' ? 'alert-dot' : 'ok-dot'}/>Model inference</span><b>{summary?.system_status || '—'}</b></div><div><span><i className="ok-dot"/>Nguồn forecast</span><b>ECMWF IFS</b></div><div><span><i className="muted-dot"/>Lượt inference gần nhất</span><b>{summary?.forecast_run_status || 'Chưa chạy'}</b></div><div><span><i className="muted-dot"/>Thu thập archive</span><b>{summary?.collection_status || 'Chưa chạy'}</b></div><div><span><i className="muted-dot"/>Archive cập nhật</span><b>{summary?.latest_collection_at ? fmt(summary.latest_collection_at, { dateStyle: 'short', timeStyle: 'short' }) : '—'}</b></div></div><div className="model-version"><span>MODEL VERSION</span><b>{summary?.model_version || '—'}</b><small>Two-stage LightGBM · 52 features · threshold 0,38</small></div></article></section>
      <div className="evaluation-note"><div><b>Kết quả test lịch sử</b><small>102.384 mẫu · threshold mưa 0,1 mm/h · ngưỡng classifier 0,38</small></div><div><span>MAE</span><b>0,170 mm/h</b></div><div><span>RMSE</span><b>0,664 mm/h</b></div><div><span>Wet F1</span><b>0,761</b></div><small className="eval-caveat">Đây là kết quả trên bộ test lưu sẵn; không phải metric đo trên live forecast hiện tại.</small></div>
      <footer>Da Nang Rainwatch <span>·</span> Dự báo mưa không phải cảnh báo ngập. Chưa kết nối dữ liệu quan trắc mưa độc lập.</footer>
    </main>
  </div>;
}

function Metric({ icon, label, value, detail, tone }) { return <article className="metric-card"><div className={`metric-icon ${tone}`}>{icon}</div><div className="metric-copy"><span>{label}</span><strong>{value}</strong><small>{detail}</small></div><ChevronDown size={15} className="metric-chevron"/></article>; }
function PanelHeader({ title, subtitle, right }) { return <div className="panel-head"><div><h3>{title}</h3><p>{subtitle}</p></div>{right}</div>; }
function Pager({ offset, limit, total, onPageChange }) {
  const pageCount = Math.max(1, Math.ceil(total / limit));
  const currentPage = Math.min(pageCount, Math.floor(offset / limit) + 1);
  const [jumpPage, setJumpPage] = useState(String(currentPage));
  useEffect(() => setJumpPage(String(currentPage)), [currentPage]);
  const pageWindow = new Set([1, pageCount]);
  for (let page = Math.max(1, currentPage - 1); page <= Math.min(pageCount, currentPage + 1); page += 1) pageWindow.add(page);
  const visiblePages = [...pageWindow].sort((a, b) => a - b);
  const submitJump = event => {
    event.preventDefault();
    const requested = Number.parseInt(jumpPage, 10);
    if (Number.isFinite(requested)) onPageChange(Math.max(1, Math.min(pageCount, requested)));
  };
  const first = total ? offset + 1 : 0;
  const last = Math.min(offset + limit, total);
  return <div className="analysis-pager"><span>{first}–{last} / {total} · Trang {currentPage}/{pageCount}</span><div className="pager-actions"><span className="pager-size">20 bản ghi/trang</span><button type="button" onClick={() => onPageChange(currentPage - 1)} disabled={currentPage <= 1}>Trước</button>
    <div className="pager-pages">{visiblePages.map((page, index) => <span className="pager-page-wrap" key={page}>{index > 0 && page - visiblePages[index - 1] > 1 && <i>…</i>}<button type="button" className={page === currentPage ? 'current' : ''} aria-current={page === currentPage ? 'page' : undefined} onClick={() => onPageChange(page)}>{page}</button></span>)}</div>
    <button type="button" onClick={() => onPageChange(currentPage + 1)} disabled={currentPage >= pageCount}>Sau</button>
    <form className="pager-jump" onSubmit={submitJump}><label htmlFor={`jump-page-${limit}`}>Đến</label><input id={`jump-page-${limit}`} type="number" min="1" max={pageCount} value={jumpPage} onChange={event => setJumpPage(event.target.value)} aria-label={`Nhảy đến trang, tối đa ${pageCount}`}/><button type="submit" disabled={total === 0}>Đi</button></form>
  </div></div>;
}
