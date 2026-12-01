using System.Diagnostics.Tracing;
using AIKernel.Kernel.Inference;

namespace AIKernel.Monolith.Preview;

internal sealed class PlacementListener : EventListener
{
    private const string SourceName = "AIKernel-DensePlacement";
    private readonly object sync = new();
    private bool ready;
    private int selectedCount;
    private PlacementSelection? selection;

    internal PlacementListener()
    {
        // EventListener can call OnEventSourceCreated before this constructor body runs.
        Volatile.Write(ref ready, true);
        foreach (var source in EventSource.GetSources()) Attach(source);
    }

    protected override void OnEventSourceCreated(EventSource eventSource)
    {
        if (Volatile.Read(ref ready)) Attach(eventSource);
    }

    private void Attach(EventSource source)
    {
        if (source.Name == SourceName && source.GetType().Assembly == typeof(DenseModelSession).Assembly)
            EnableEvents(source, EventLevel.Informational);
    }

    protected override void OnEventWritten(EventWrittenEventArgs data)
    {
        if (data.EventId != 1 || data.EventName != "Selected" || data.EventSource.Name != SourceName)
            return;

        lock (sync)
        {
            selectedCount++;
            if (data.Payload is [string backend, string requested, string capabilities, string reason, int ordinal])
                selection = new(backend, requested, capabilities, reason, ordinal);
        }
    }

    internal PlacementSelection GetRequiredSelection(DenseModelSession session)
    {
        lock (sync)
        {
            if (selectedCount != 1 || selection is null || selection.Backend != session.ExecutionBackend)
                throw new InvalidDataException("Kernel did not emit one matching AIKernel-DensePlacement Selected event.");
            return selection;
        }
    }
}

internal sealed record PlacementSelection(string Backend, string Requested, string Capabilities, string Reason, int Ordinal);
