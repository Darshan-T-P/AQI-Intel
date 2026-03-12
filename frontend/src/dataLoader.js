// This file will handle the data loading from CSVs
import Papa from "papaparse";

const loadCSV = (url) => {
  return new Promise((resolve, reject) => {
    Papa.parse(url, {
      download: true,
      header: true,
      dynamicTyping: true,
      skipEmptyLines: true,
      complete: (results) => {
        resolve(results.data);
      },
      error: (error) => {
        reject(error);
      },
    });
  });
};

export const fetchDashboardData = async () => {
  try {
    const [riskZones, economicViability, collectionHubs] = await Promise.all([
      loadCSV("/burn_risk_zones.csv"),
      loadCSV("/economic_viability.csv"),
      loadCSV("/collection_hubs.csv"),
    ]);

    return {
      riskZones,
      economicViability,
      collectionHubs,
    };
  } catch (error) {
    console.error("Error loading CSV data:", error);
    throw error;
  }
};
