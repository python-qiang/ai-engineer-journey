import LoginForm from "@/components/LoginForm";

export const dynamic = "force-dynamic";

export default async function LoginPage({ searchParams }: { searchParams: Promise<{ next?: string }> }) {
  const { next } = await searchParams;
  return (
    <main>
      <h1>Codebase Intelligence</h1>
      <section aria-labelledby="login-title">
        <h2 id="login-title">登录</h2>
        <LoginForm next={next ?? null} />
      </section>
    </main>
  );
}
