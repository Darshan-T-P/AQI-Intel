import React, { useState, useEffect } from 'react';
import { 
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, LabelList,
  ScatterChart, Scatter, ZAxis
} from 'recharts';
import { Leaf, Flame, Factory, IndianRupee, MapPin, AlertTriangle, TrendingUp } from 'lucide-react';
import { fetchDashboardData } from './dataLoader';

// === Components ===

// Summary Card Component
const SummaryCard = ({ title, value, subtext, icon: Icon, type = 'default' }) => {
  return (
    <div className={`glass-card summary-item ${type}`}>
      <div className="summary-label">
        <Icon size={18} />
        {title}
      </div>
      <div className="summary-value">{value}</div>
      {subtext && <div className="summary-subtext">{subtext}</div>}
    </div>
  );
};

// Economic Viability Chart Component
const EconomicChart = ({ data }) => {
  // Format data for Recharts
  const chartData = data.map(item => ({
    name: item.use_case.replace('_', ' ').toUpperCase(),
    'Net Value (Cr)': parseFloat((item.net_value_crore).toFixed(2)),
    'Revenue (Cr)': parseFloat((item.gross_value_crore).toFixed(2)),
    'Cost (Cr)': parseFloat((item.total_cost_crore).toFixed(2))
  })).sort((a, b) => b['Net Value (Cr)'] - a['Net Value (Cr)']);

  return (
    <div className="glass-card">
      <div className="section-header">
        <h2 className="section-title">
          <IndianRupee className="text-accent" />
          Economic Viability by Alternative Use
        </h2>
      </div>
      <div className="chart-container">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={chartData} margin={{ top: 20, right: 30, left: 20, bottom: 60 }}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="name" tick={{ fill: '#94a3b8' }} angle={-45} textAnchor="end" height={80} />
            <YAxis tick={{ fill: '#94a3b8' }} tickFormatter={(val) => `₹${val}Cr`} />
            <Tooltip
              contentStyle={{ backgroundColor: '#1e293b', borderColor: 'rgba(255,255,255,0.1)', borderRadius: '8px' }}
              itemStyle={{ color: '#f8fafc' }}
            />
            <Bar dataKey="Net Value (Cr)" fill="#38bdf8" radius={[4, 4, 0, 0]}>
              <LabelList dataKey="Net Value (Cr)" position="top" fill="#94a3b8" formatter={(val) => `₹${val}`} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};

// Hubs Table Component
const HubsTable = ({ data }) => {
  return (
    <div className="glass-card">
      <div className="section-header">
        <h2 className="section-title">
          <Factory className="text-secondary" />
          Recommended Collection Hubs
        </h2>
      </div>
      <div className="table-container">
        <table>
          <thead>
            <tr>
              <th>Hub ID</th>
              <th>Location (Lat, Lon)</th>
              <th>Burns Served</th>
              <th>Total Capacity (Tons)</th>
            </tr>
          </thead>
          <tbody>
            {data.map((hub) => (
              <tr key={hub.hub_id}>
                <td>
                  <span className="badge" style={{ background: 'rgba(56, 189, 248, 0.2)', color: '#38bdf8' }}>
                    HUB-{Math.round(hub.hub_id).toString().padStart(2, '0')}
                  </span>
                </td>
                <td>
                  <div className="flex items-center gap-2">
                    <MapPin size={14} className="text-secondary" />
                    {hub.latitude.toFixed(2)}, {hub.longitude.toFixed(2)}
                  </div>
                </td>
                <td>{hub.serves_burns.toLocaleString()}</td>
                <td style={{ fontWeight: 600 }}>{hub.total_biomass.toLocaleString(undefined, { maximumFractionDigits: 0 })} Tons</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

// Risk Map (Scatter) Component
const VirtualRiskMap = ({ data }) => {
    // Simplify for render - take top 1000 highest risks to avoid browser lag
    const chartData = data
      .sort((a,b) => b.burn_probability - a.burn_probability)
      .slice(0, 1000)
      .map(item => ({
        x: item.longitude,
        y: item.latitude,
        z: item.burn_probability * 100, // Size by risk
        risk: item.risk_level
      }));

    return (
      <div className="glass-card">
        <div className="section-header">
          <h2 className="section-title">
            <AlertTriangle className="text-danger" />
            High Risk Zones Overview
          </h2>
        </div>
        <div className="chart-container">
           <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" dataKey="x" name="Longitude" domain={['auto', 'auto']} tickFormatter={(val) => val.toFixed(1)} />
              <YAxis type="number" dataKey="y" name="Latitude" domain={['auto', 'auto']} tickFormatter={(val) => val.toFixed(1)} />
              <ZAxis type="number" dataKey="z" range={[10, 100]} name="Risk %" />
              <Tooltip cursor={{ strokeDasharray: '3 3' }} 
                       content={({ active, payload }) => {
                          if (active && payload && payload.length) {
                            return (
                              <div className="custom-tooltip">
                                <p><strong>Lat:</strong> {payload[1].value.toFixed(2)}</p>
                                <p><strong>Lon:</strong> {payload[0].value.toFixed(2)}</p>
                                <p><strong>Risk:</strong> <span style={{color: '#ef4444'}}>{payload[2].value.toFixed(1)}%</span></p>
                              </div>
                            );
                          }
                          return null;
                       }}
              />
              <Scatter data={chartData} fill="#ef4444" fillOpacity={0.6} />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </div>
    );
};


// === Main Application ===

export default function App() {
  const [data, setData] = useState({ riskZones: [], economicViability: [], collectionHubs: [] });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    const loadData = async () => {
      try {
        const dashboardData = await fetchDashboardData();
        setData(dashboardData);
        setLoading(false);
      } catch (err) {
        setError(err.message || "Failed to load dashboard data. Ensure CSV files are present in the public directory.");
        setLoading(false);
      }
    };

    loadData();
  }, []);

  if (loading) {
    return (
      <div className="loader-container">
        <div className="spinner"></div>
        <p>Loading predictive models & economic data...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="loader-container">
        <AlertTriangle size={48} className="text-danger" />
        <h2>Error Loading Dashboard</h2>
        <p className="text-secondary">{error}</p>
      </div>
    );
  }

  const { riskZones, economicViability, collectionHubs } = data;

  // Calculate top-level metrics
  const totalBiomass = collectionHubs.reduce((sum, hub) => sum + hub.total_biomass, 0);
  const highRiskCount = riskZones.filter(zone => zone.risk_level === 'High').length;
  // If no high risk text strictly found, just fall back to probability > 70%
  const actualHighRiskCount = highRiskCount || riskZones.filter(zone => zone.burn_probability > 0.7).length;
  const bestUse = economicViability.length > 0 ? economicViability[0] : null;

  return (
    <div className="dashboard-container">
      {/* Header */}
      <header className="header">
        <div>
          <h1 className="header-title">AQI Intel</h1>
          <p className="header-subtitle">Burn Prediction & Economic Viability Analysis Platform</p>
        </div>
      </header>

      {/* Top Level Metrics */}
      <div className="summary-grid">
        <SummaryCard 
          title="Total Biomass Burned" 
          value={`${(totalBiomass / 1000000).toFixed(1)}M Tons`}
          subtext="Estimated from Fire Radiative Power (FRP)"
          icon={Flame}
          type="warning"
        />
        <SummaryCard 
          title="High Risk Zones" 
          value={actualHighRiskCount.toLocaleString()}
          subtext="Areas requiring immediate intervention"
          icon={AlertTriangle}
          type="danger"
        />
        <SummaryCard 
          title="Best Alternative" 
          value={bestUse ? bestUse.use_case.replace('_',' ').toUpperCase() : 'N/A'}
          subtext={bestUse ? `Potential value: ₹${bestUse.net_value_crore.toFixed(1)} Crores` : ''}
          icon={Leaf}
          type="success"
        />
        <SummaryCard 
          title="Farmer Incentive" 
          value={`₹2,500/Acre`}
          subtext="Avg income required to prevent burning"
          icon={TrendingUp}
          type="info"
        />
      </div>

      {/* Main Content Areas */}
      <div className="main-grid">
        
        {/* Left Column - Takes up 2/3 */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
          <EconomicChart data={economicViability} />
          <HubsTable data={collectionHubs} />
        </div>

        {/* Right Column - Takes up 1/3 */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
           <VirtualRiskMap data={riskZones} />
           
           {/* Insight Panel */}
           <div className="glass-card" style={{ padding: '2rem' }}>
             <h3 className="section-title text-accent mb-4" style={{ marginBottom: '1rem' }}>
               <Flame /> Executive Insight
             </h3>
             <p className="text-secondary" style={{ marginBottom: '1rem', lineHeight: 1.6 }}>
               Our predictive models indicate <strong className="text-primary">{actualHighRiskCount.toLocaleString()}</strong> grid locations are at high risk of agricultural burning within the next 7-14 days. 
             </p>
             <p className="text-secondary" style={{ marginBottom: '1rem', lineHeight: 1.6 }}>
               Instead of penalization, mobilizing resources to commercialize this residue as <strong className="text-primary">{bestUse ? bestUse.use_case.replace('_',' ').toUpperCase() : ''}</strong> offers a <strong className="text-primary">₹{(bestUse ? bestUse.net_value_crore : 0).toLocaleString()} Crore</strong> market opportunity.
             </p>
             <div style={{ padding: '1rem', background: 'rgba(16, 185, 129, 0.1)', borderRadius: '8px', border: '1px solid rgba(16, 185, 129, 0.2)', marginTop: '1.5rem' }}>
               <strong style={{ color: '#10b981', display: 'block', marginBottom: '0.5rem' }}>Action Recommended:</strong>
               <span style={{ color: '#94a3b8', fontSize: '0.9rem' }}>Deploy collection fleets to the {collectionHubs.length} strategically optimized hubs to intercept biomass before combustion events occur.</span>
             </div>
           </div>
        </div>
      </div>
    </div>
  );
}
