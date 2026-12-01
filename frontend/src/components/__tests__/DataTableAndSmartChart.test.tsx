import "@testing-library/jest-dom/vitest";
import { describe, expect, it } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { DataTable } from "../data/DataTable";
import { SmartChart } from "../charts/SmartChart";
import { KeySettingsModal } from "../ui/StateViews";

if (typeof globalThis.ResizeObserver === "undefined") {
  globalThis.ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
}

describe("DataTable NULL alignment", () => {
  it("renders placeholder cells for null/empty values so subsequent columns do not shift left", () => {
    const rows = [
      { order_id: "ORD-1", product: null, quantity: 3, revenue: 150 },
      { order_id: "ORD-2", product: "Mouse", quantity: null, revenue: 50 },
    ];
    const { container } = render(
      <DataTable rows={rows} columns={["order_id", "product", "quantity", "revenue"]} />
    );

    const bodyRows = container.querySelectorAll("tbody tr");
    expect(bodyRows).toHaveLength(2);

    const firstRowCells = bodyRows[0].querySelectorAll("td");
    expect(firstRowCells).toHaveLength(4);
    expect(firstRowCells[0].textContent).toBe("ORD-1");
    expect(firstRowCells[1].textContent).toBe("—");
    expect(firstRowCells[2].textContent).toBe("3");
    expect(firstRowCells[3].textContent).toBe("150");

    const secondRowCells = bodyRows[1].querySelectorAll("td");
    expect(secondRowCells).toHaveLength(4);
    expect(secondRowCells[1].textContent).toBe("Mouse");
    expect(secondRowCells[2].textContent).toBe("—");
    expect(secondRowCells[3].textContent).toBe("50");
  });
});

describe("SmartChart KPI suppression & explicit chart types", () => {
  it("renders a KPI stat card instead of a bar chart for 1x1 scalar KPI results", () => {
    render(
      <SmartChart
        rows={[{ total_revenue: 42500 }]}
        columns={["total_revenue"]}
        spec={{ chart_type: "bar", title: "Total Revenue", x: "total_revenue", y: "total_revenue" }}
      />
    );
    expect(screen.getByText("Total Revenue")).toBeInTheDocument();
    expect(screen.getByText("42,500")).toBeInTheDocument();
    expect(screen.queryByText("Data view")).not.toBeInTheDocument();
  });

  it("renders chart container when explicit line chart type is requested", () => {
    const { container } = render(
      <SmartChart
        rows={[
          { month: "2025-01-01", revenue: 1000 },
          { month: "2025-02-01", revenue: 1500 },
        ]}
        columns={["month", "revenue"]}
        spec={{ chart_type: "line", title: "Monthly Revenue", x: "month", y: "revenue" }}
      />
    );
    expect(screen.getByText("Monthly Revenue")).toBeInTheDocument();
    expect(container.querySelector(".recharts-responsive-container")).toBeInTheDocument();
  });
});

describe("KeySettingsModal draft key preservation", () => {
  it("does not clear typed API key when parent re-renders with a new onClose reference", () => {
    const { rerender } = render(
      <KeySettingsModal
        open={true}
        onClose={() => {}}
        apiKey=""
        adminKey=""
        onSave={() => {}}
      />
    );

    const apiInput = screen.getByLabelText("Standard API Key") as HTMLInputElement;
    const adminInput = screen.getByLabelText("Admin API Key (dataset & history deletion)") as HTMLInputElement;

    fireEvent.change(apiInput, { target: { value: "my-api-key-123" } });
    expect(apiInput.value).toBe("my-api-key-123");

    // Simulate parent re-render (e.g. WebSocket status tick) passing a fresh inline onClose
    rerender(
      <KeySettingsModal
        open={true}
        onClose={() => {}}
        apiKey=""
        adminKey=""
        onSave={() => {}}
      />
    );

    expect(apiInput.value).toBe("my-api-key-123");
    fireEvent.change(adminInput, { target: { value: "my-admin-key-456" } });
    expect(apiInput.value).toBe("my-api-key-123");
    expect(adminInput.value).toBe("my-admin-key-456");
  });
});
