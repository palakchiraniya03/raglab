// Scroll to a source card and briefly highlight it (shared by the answer's [Source N] links and the grounding badge).
export function scrollToSource(msgIdx: number, sourceIdx: number) {
  document.getElementById(`source-${msgIdx}-${sourceIdx}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  const el = document.getElementById(`source-${msgIdx}-${sourceIdx}`);
  if (el) {
    el.style.transition = 'box-shadow 0.3s';
    el.style.boxShadow = '0 0 0 2px #10b981';
    setTimeout(() => { el.style.boxShadow = 'none'; }, 2000);
  }
}

export function renderMessageContent(content: string, msgIdx: number) {
  const citationRegex = /\[Source\s+(\d+)\]/g;
  const parts = [];
  let lastIndex = 0;
  let match;

  while ((match = citationRegex.exec(content)) !== null) {
    if (match.index > lastIndex) {
      parts.push(content.substring(lastIndex, match.index));
    }
    const sourceIdx = parseInt(match[1], 10);
    parts.push(
      <a
        key={`cite-${msgIdx}-${match.index}`}
        href={`#source-${msgIdx}-${sourceIdx}`}
        onClick={(e) => {
          e.preventDefault();
          scrollToSource(msgIdx, sourceIdx);
        }}
        className="inline-flex items-center justify-center bg-[#252525] hover:bg-[#333] border border-[#444] text-[10px] text-gray-300 font-mono px-1.5 py-0.5 rounded mx-1 align-text-bottom transition-colors cursor-pointer no-underline"
        title={`View Source ${sourceIdx}`}
      >
        {sourceIdx}
      </a>
    );
    lastIndex = citationRegex.lastIndex;
  }
  if (lastIndex < content.length) {
    parts.push(content.substring(lastIndex));
  }
  return <>{parts}</>;
}
