import React, { useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";
import { openUrl } from "@tauri-apps/plugin-opener";
import { Check, Copy } from "lucide-react";

interface MarkdownContentProps {
  content: string;
}

function extractText(node: React.ReactNode): string {
  if (typeof node === "string" || typeof node === "number") {
    return String(node);
  }
  if (Array.isArray(node)) {
    return node.map(extractText).join("");
  }
  if (React.isValidElement<{ children?: React.ReactNode }>(node)) {
    return extractText(node.props.children);
  }
  return "";
}

const CodeBlock: React.FC<{
  language?: string;
  children: React.ReactNode;
}> = ({ language, children }) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    const raw = extractText(children).replace(/\n$/, "");
    navigator.clipboard.writeText(raw);
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  return (
    <div className="my-3 rounded-xl overflow-hidden bg-[#0c1018] border border-[#1f293b]">
      <div className="flex items-center justify-between px-3.5 py-1.5 bg-[#121824] border-b border-[#1f293b] text-[11px] text-[#808ba0]">
        <span className="font-mono uppercase tracking-wider text-[10px] text-[#9aa4b8]">
          {language || "code"}
        </span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 px-2 py-0.5 rounded hover:bg-[#1c2536] text-[#9aa4b8] hover:text-[#f3f6fb] transition-colors cursor-pointer"
        >
          {copied ? (
            <>
              <Check className="w-3 h-3 text-emerald-400" />
              <span className="text-emerald-300">Copied</span>
            </>
          ) : (
            <>
              <Copy className="w-3 h-3" />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>
      <pre className="p-3.5 overflow-x-auto text-[12.5px] leading-relaxed font-mono m-0">
        {children}
      </pre>
    </div>
  );
};

export const MarkdownContent: React.FC<MarkdownContentProps> = React.memo(
  ({ content }) => {
    const rehypePlugins = useMemo(
      () => [[rehypeHighlight, { detect: false, ignoreMissing: true }] as never],
      []
    );

    return (
      <div className="text-[13.5px] leading-[1.68] text-[#e6ecf5] break-words space-y-2.5">
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          rehypePlugins={rehypePlugins}
          components={{
            h1: ({ children }) => (
              <h1 className="text-lg font-bold text-[#f3f6fb] mt-4 mb-2 pb-1 border-b border-[#1e2738]">
                {children}
              </h1>
            ),
            h2: ({ children }) => (
              <h2 className="text-base font-bold text-[#f3f6fb] mt-4 mb-1.5">
                {children}
              </h2>
            ),
            h3: ({ children }) => (
              <h3 className="text-sm font-semibold text-[#f3f6fb] mt-3 mb-1">
                {children}
              </h3>
            ),
            p: ({ children }) => (
              <p className="my-0 leading-[1.68]">{children}</p>
            ),
            ul: ({ children }) => (
              <ul className="list-disc pl-5 space-y-1 my-2 marker:text-[#687389]">
                {children}
              </ul>
            ),
            ol: ({ children }) => (
              <ol className="list-decimal pl-5 space-y-1 my-2 marker:text-[#808ba0]">
                {children}
              </ol>
            ),
            li: ({ children }) => <li className="leading-[1.6]">{children}</li>,
            blockquote: ({ children }) => (
              <blockquote className="border-l-2 border-[#f5a623]/60 pl-3.5 py-0.5 my-2.5 text-[#b5c0d4] bg-[#131926]/60 rounded-r-lg">
                {children}
              </blockquote>
            ),
            hr: () => <hr className="border-[#1f293b] my-4" />,
            a: ({ href, children }) => (
              <a
                href={href}
                onClick={(e) => {
                  if (href && /^https?:\/\//i.test(href)) {
                    e.preventDefault();
                    openUrl(href).catch(() => {});
                  }
                }}
                className="text-[#f5b038] hover:underline underline-offset-2 cursor-pointer"
              >
                {children}
              </a>
            ),
            table: ({ children }) => (
              <div className="my-3 overflow-x-auto rounded-lg border border-[#222c3e]">
                <table className="w-full text-xs border-collapse">
                  {children}
                </table>
              </div>
            ),
            thead: ({ children }) => (
              <thead className="bg-[#141a26] text-[#cfd8e8]">{children}</thead>
            ),
            th: ({ children }) => (
              <th className="px-3 py-2 text-left font-semibold border-b border-[#222c3e]">
                {children}
              </th>
            ),
            td: ({ children }) => (
              <td className="px-3 py-2 border-t border-[#1c2434] text-[#d5deed]">
                {children}
              </td>
            ),
            pre: ({ children }) => {
              let language: string | undefined;
              if (
                React.isValidElement<{ className?: string }>(children) &&
                typeof children.props.className === "string"
              ) {
                const match = children.props.className.match(/language-([\w-]+)/);
                if (match) language = match[1];
              }
              return <CodeBlock language={language}>{children}</CodeBlock>;
            },
            code: ({ className, children, ...props }) => {
              const isBlock = Boolean(
                className && /(?:language-|hljs)/.test(className)
              );
              if (isBlock) {
                return (
                  <code className={className} {...props}>
                    {children}
                  </code>
                );
              }
              return (
                <code
                  className="px-1.5 py-0.5 rounded-md bg-[#18202e] border border-[#242f43] font-mono text-[12px] text-[#fbd38d]"
                  {...props}
                >
                  {children}
                </code>
              );
            },
          }}
        >
          {content}
        </ReactMarkdown>
      </div>
    );
  }
);

MarkdownContent.displayName = "MarkdownContent";
