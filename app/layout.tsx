import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Hybrid RAG Book Search",
  description:
    "Upload any English book (.txt or .pdf) for chunk-level Hybrid RAG combining Sparse TF-IDF, Dense BERT 384d embeddings, and Reciprocal Rank Fusion.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full flex flex-col font-sans">{children}</body>
    </html>
  );
}
